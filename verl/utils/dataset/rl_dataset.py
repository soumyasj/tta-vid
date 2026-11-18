# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import copy
import logging
import os
import re
from collections import defaultdict
from typing import List, Optional, Union
import fcntl
import datasets
import numpy as np
import torch
from omegaconf import DictConfig, ListConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin
import random

import verl.utils.torch_functional as verl_F
from verl.utils.model import compute_position_id_with_mask

logger = logging.getLogger(__name__)


def collate_fn(data_list: list[dict]) -> dict:
    """
    Collate a batch of sample dicts into batched tensors and arrays.

    Args:
        data_list: List of dicts mapping feature names to torch.Tensor or other values.

    Returns:
        Dict where tensor entries are stacked into a torch.Tensor of shape
        (batch_size, \*dims) and non-tensor entries are converted to
        np.ndarray of dtype object with shape (batch_size,).
    """
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key].append(val)
            else:
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.array(val, dtype=object)

    return {**tensors, **non_tensors}


class RLHFDataset(Dataset):
    """
    Load and preprocess RLHF data from Parquet files.

    - Caches files locally.
    - Reads into a HuggingFace Dataset and tokenizes prompts.
    - Optionally handles images/videos via a ProcessorMixin.
    - Filters prompts over a max length.
    - Supports resuming from checkpoints.

    Args:
        data_files (str or list): Path(s) to Parquet file(s).
        tokenizer (PreTrainedTokenizer): For the tokenization of text to token IDs.
        config (DictConfig): Options like cache_dir, prompt_key, max_prompt_length, truncation, etc.
        processor (ProcessorMixin, optional): Multimodal preprocessor for images/videos.
    """

    def __init__(
        self,
        data_files: Union[str, List[str]],
        tokenizer: PreTrainedTokenizer,
        config: DictConfig,
        mode: str = "train",
        processor: Optional[ProcessorMixin] = None,
    ):
        if not isinstance(data_files, (List, ListConfig)):
            data_files = [data_files]

        self.data_files = copy.deepcopy(data_files)
        self.original_data_files = copy.deepcopy(data_files)  # use for resume
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.epoch = 0
        self.frame_dist_path = config.get("frame_dist_path", "")
        self.uniform_frames = bool(config.get("uniform_frames", False))
        self.num_frames = int(config.get("num_frames", 4))   # frames drawn per question per epoch (data.num_frames)
        self.mode = mode
        # two-pass description-conditioned frame selection: __getitem__ returns a
        # text-only "describe the expected visual evidence" prompt plus the full
        # frame list; frame sampling and the answer prompt are built in the
        # trainer after pass-1 generation (see trainer/ppo/two_pass_utils.py).
        self.two_pass = bool(config.get("two_pass", False))
        # learnable universal per-frame selector (see trainer/ppo/frame_selector.py): when enabled,
        # the 4 frames are sampled from p_theta(frame | CLIP frame, CLIP question, time) instead of
        # the per-video bandit distribution. The bandit .npy is still read (fallback + optional mix).
        self.frame_selector_cfg = config.get("frame_selector", None)
        self.frame_selector = None
        if self.frame_selector_cfg is not None and self.frame_selector_cfg.get("enable", False):
            from verl.trainer.ppo.frame_selector import FrameSelectorSampler
            self.frame_selector = FrameSelectorSampler(self.frame_selector_cfg, self.frame_dist_path)
        self.batch_size = config.get("train_batch_size", "")
        self.cache_dir = os.path.expanduser(config.get("cache_dir", "~/.cache/verl/rlhf"))
        self.prompt_key = config.get("prompt_key", "prompt")
        self.image_key = config.get("image_key", "images")
        self.video_key = config.get("video_key", "videos")
        self.max_prompt_length = config.get("max_prompt_length", 1024)
        self.return_raw_chat = config.get("return_raw_chat", False)
        self.return_full_prompt = config.get("return_full_prompt", False)
        self.truncation = config.get("truncation", "error")
        self.filter_overlong_prompts = config.get("filter_overlong_prompts", True)
        if self.processor is not None:
            from verl.utils.dataset.preprocessor import map_processor_to_preprocessor
            self.preprocessor = map_processor_to_preprocessor(self.processor)(self.processor, image_key=self.image_key, video_key=self.video_key)

        self.num_workers = config.get("filter_overlong_prompts_workers", max(1, os.cpu_count() // 4))
        self.num_workers = min(self.num_workers, os.cpu_count())
        self.use_shm = config.get("use_shm", False)
        self.chat_template_func = config.get("chat_template_func", None)
        self.need_tools_kwargs = config.get("need_tools_kwargs", False)
        self.filter_prompts = config.get("filter_prompts", True)
        self.serialize_dataset = False
        self._download()
        self._read_files_and_tokenize()

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        data_files = self.data_files if not use_origin_parquet else self.original_data_files
        for i, parquet_file in enumerate(data_files):
            self.data_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.data_files:
            # read parquet files and cache
            dataframe = datasets.load_dataset("parquet", data_files=parquet_file)["train"]
            dataframes.append(dataframe)
        self.dataframe: datasets.Dataset = datasets.concatenate_datasets(dataframes)

        print(f"dataset len: {len(self.dataframe)}")

        # filter out too long prompts
        if self.filter_overlong_prompts:
            tokenizer = self.tokenizer
            processor = self.processor
            prompt_key = self.prompt_key
            image_key = self.image_key
            video_key = self.video_key

            if processor is not None:

                def doc2len(doc) -> int:
                    messages = self._build_messages(doc)
                    raw_prompt = self.processor.apply_chat_template(
                        messages, add_generation_prompt=True, tokenize=False
                    )
                    images = (
                        [self.preprocessor.process_image(image) for image in messages.pop(image_key)] if image_key in messages else None
                    )
                    videos = (
                        [self.preprocessor.process_video(video) for video in messages.pop(video_key)] if video_key in messages else None
                    )

                    return len(processor(text=[raw_prompt], images=images, videos=videos)["input_ids"][0])

            else:

                def doc2len(doc) -> int:
                    return len(tokenizer.apply_chat_template(doc[prompt_key], add_generation_prompt=True))

            self.dataframe = self.dataframe.filter(
                lambda doc: doc2len(doc) <= self.max_prompt_length,
                num_proc=self.num_workers,
                desc=f"Filtering prompts longer than {self.max_prompt_length} tokens",
            )

            print(f"filter dataset len: {len(self.dataframe)}")

    def resume_dataset_state(self):
        self.serialize_dataset = not hasattr(self, "original_data_files")
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r"old dataloader ckpt file is used, please train from scratch for better ckpt performance")

    def __len__(self):
        # if self.mode == "train":
        #     return len(self.dataframe)*self.batch_size
        # else:
        #     return len(self.dataframe)
        return len(self.dataframe)

    def _build_messages(self, example: dict):
        messages: list = example.pop(self.prompt_key)

        if self.image_key in example or self.video_key in example:
            for message in messages:
                content = message["content"]
                content_list = []
                segments = re.split("(<image>|<video>)", content)


                segments = [item for item in segments if item != ""]
                

                for segment in segments:
                    if segment == "<image>":
                        content_list.append({"type": "image"})
                    elif segment == "<video>":
                        content_list.append({"type": "video"})
                    else:
                        content_list.append({"type": "text", "text": segment})
                message["content"] = content_list

        return messages
        

    def _current_bandit_prob(self, image_dicts):
        """Resolve video id and the up-to-date bandit frame distribution for a row."""
        frame_dist = np.load(self.frame_dist_path, allow_pickle=True).item()
        try:
            video_id = image_dicts[0]['image'].split('/')[-2]
            dist_list = frame_dist[video_id]
        except Exception:
            video_id = image_dicts[0]['image'].split('/')[-3] + '/' + image_dicts[0]['image'].split('/')[-2]
            dist_list = frame_dist[video_id]

        if self.mode == "train":
            target_idx = self.epoch + 1  # seed at 0, epoch e at e+1
            effective_idx = min(target_idx, len(dist_list) - 1)
        else:
            effective_idx = len(dist_list) - 1

        prob = dist_list[effective_idx]
        prob = prob / max(prob.sum(), 1e-12)
        return video_id, np.asarray(prob, dtype=np.float32)

    def _getitem_two_pass(self, item):
        """Pass-1 row: text-only description prompt + everything the trainer
        needs to select frames and build the pass-2 answer prompt."""
        from verl.trainer.ppo.two_pass_utils import (
            build_description_prompt,
            extract_question_block,
            extract_question_line,
        )

        row_dict: dict = self.dataframe[item]

        all_images = [dict(d) for d in row_dict.pop(self.image_key)]
        video_id, bandit_prob = self._current_bandit_prob(all_images)

        messages = row_dict.pop(self.prompt_key)
        orig_content = messages[-1]["content"]

        desc_messages = [{"role": "user", "content": build_description_prompt(orig_content)}]
        if self.processor is not None:
            raw_prompt = self.processor.apply_chat_template(desc_messages, add_generation_prompt=True, tokenize=False)
        else:
            raw_prompt = self.tokenizer.apply_chat_template(desc_messages, add_generation_prompt=True, tokenize=False)
        model_inputs = self.tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = model_inputs.pop("input_ids")
        attention_mask = model_inputs.pop("attention_mask")

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and "Qwen2VLImageProcessor" in self.processor.image_processor.__class__.__name__:
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                attention_mask=attention_mask[0],
            )  # (3, seq_len); text-only, degenerates to standard positions
        else:
            position_ids = compute_position_id_with_mask(attention_mask)[0]

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
        row_dict["raw_prompt_ids"] = raw_prompt_ids

        row_dict["all_images"] = all_images
        row_dict["orig_prompt_content"] = orig_content
        row_dict["question_block"] = extract_question_block(orig_content)
        row_dict["question_line"] = extract_question_line(orig_content)
        row_dict["video_id"] = video_id
        row_dict["bandit_prob"] = bandit_prob
        row_dict["frame_distribution_path"] = self.frame_dist_path

        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index
        row_dict["tools_kwargs"] = row_dict.get("extra_info", {}).get("tools_kwargs", {})
        row_dict["interaction_kwargs"] = row_dict.get("extra_info", {}).get("interaction_kwargs", {})
        return row_dict

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """

        if self.two_pass:
            return self._getitem_two_pass(item)

        # ---- OLD CODE ------

        # distribution_idx = self.epoch if self.mode == "train" else -1
        # row_dict: dict = self.dataframe[item]
        # frame_dist = np.load(self.frame_dist_path, allow_pickle=True).item()
        # try:
        #     video_id = row_dict[self.image_key][0]['image'].split('/')[-2]
        #     current_frame_dist = frame_dist[video_id]
        # except:
        #     video_id = row_dict[self.image_key][0]['image'].split('/')[-3] + '/' + row_dict[self.image_key][0]['image'].split('/')[-2]
        #     current_frame_dist = frame_dist[video_id]
        # current_frame_prob = current_frame_dist[distribution_idx] / current_frame_dist[distribution_idx].sum()  # assuming epoch 0 for sampling during data loading
        # row_dict[self.image_key] = np.random.choice(row_dict[self.image_key], size=4, replace=False, p=current_frame_prob) 
        # row_dict[self.image_key] = sorted(list(row_dict[self.image_key]), key=lambda x: x['image'])
        # row_dict['frame_paths'] = row_dict[self.image_key].copy() # for sampled frames
        # row_dict['frame_distribution_path'] = self.frame_dist_path # for sampled frames


        # ---- NEW CODE ------
        # ...existing code...
        # Use the latest available distribution; once the current epoch slot exists, it will be used.
        # Keep 0 as seed; epoch e usually reads from last available (previous epoch result)
        distribution_idx = self.epoch if self.mode == "train" else -1

        row_dict: dict = self.dataframe[item]

        frame_dist = np.load(self.frame_dist_path, allow_pickle=True).item()


        # original setting
        try:
            video_id = row_dict[self.image_key][0]['image'].split('/')[-2]
            current_frame_dist_list = frame_dist[video_id]
            from_uniform_adap = "uniform40frames_adap" in row_dict[self.image_key][0]['image']
        except Exception:
            video_id = row_dict[self.image_key][0]['image'].split('/')[-3] + '/' + row_dict[self.image_key][0]['image'].split('/')[-2]
            current_frame_dist_list = frame_dist[video_id]
            from_uniform_adap = False
        

        # current_frame_dist_list = frame_dist[video_id]

        # Prefer the most up-to-date distribution:
        # - If train: target slot for epoch e is e+1; if it doesn't exist yet, fallback to last available.
        # - If eval: always use last available.
        if self.mode == "train":
            target_idx = self.epoch + 1  # seed at 0, epoch e at e+1
            effective_idx = min(target_idx, len(current_frame_dist_list) - 1)
        else:
            effective_idx = len(current_frame_dist_list) - 1

        current_frame_prob = current_frame_dist_list[effective_idx]
        current_frame_prob = current_frame_prob / max(current_frame_prob.sum(), 1e-12)

        # print(f"len(images): {len(row_dict[self.image_key])}, len(probs): {len(current_frame_prob)}, video_id: {video_id}")

        if len(row_dict[self.image_key]) != len(current_frame_prob):
            n_missing = len(current_frame_prob) - len(row_dict[self.image_key])
            if n_missing > 0:
                # Pad with last frame
                last_frame = row_dict[self.image_key][-1]
                row_dict[self.image_key].extend([last_frame.copy() for _ in range(n_missing)])
                print(f"🔄 Padded {n_missing} frames for video_id: {video_id}")
            else:
                print(f"❌ More images than probs for video_id: {video_id}, skipping sample.")
                raise ValueError(f"More images than probs for video_id: {video_id}")

        # For single sample view input/change this code for other exps

        # ---- learnable frame selector: replace the bandit distribution by p_theta ----
        if self.frame_selector is not None:
            fs_prob = self.frame_selector.probs(
                video_id,
                [x['image'] for x in row_dict[self.image_key]],
                row_dict[self.prompt_key],
                bandit_prob=current_frame_prob,
                bandit_seed=current_frame_dist_list[0],
            )
            if fs_prob is not None:
                current_frame_prob = fs_prob
            else:
                print(f"⚠️ frame_selector: {video_id} not in selector cache, using bandit distribution")
            # the trainer's frame-selector update needs the question of every row
            row_dict['fs_prompt'] = copy.deepcopy(row_dict[self.prompt_key])

        # data.uniform_frames=True: plain random sampling, ignoring the CLIP seed and the bandit updates
        if self.uniform_frames:
            current_frame_prob = np.full(len(row_dict[self.image_key]), 1.0 / len(row_dict[self.image_key]))

        # ---- Original -----
        # sample frame POSITIONS (same distribution as choosing the items directly) so the bandit can be
        # credited by position: filename numbers are 0-based for longvbench/scivideobench/videommmu but
        # 1-based for videomme/mmvu, and the old "filename - 1" arm index was off by one for the former.
        _all_frames = row_dict[self.image_key]
        _arm_idxs = np.random.choice(
            len(_all_frames),
            size=self.num_frames,  # data.num_frames, default 4
            replace=False,
            p=current_frame_prob
        )
        _arm_idxs = sorted(_arm_idxs.tolist(), key=lambda j: _all_frames[j]['image'])  # same order as below
        row_dict['frame_arm_idxs'] = np.array(_arm_idxs, dtype=np.int64)
        row_dict[self.image_key] = [_all_frames[j] for j in _arm_idxs]

        # ----- Modified ------
        # _seed = int(hash((video_id, self.epoch)) & 0xFFFFFFFF)
        # rng = np.random.default_rng(seed=_seed)
        # row_dict[self.image_key] = rng.choice(
        #     row_dict[self.image_key],
        #     size=4,
        #     replace=False,
        #     p=current_frame_prob
        # )

        row_dict[self.image_key] = sorted(list(row_dict[self.image_key]), key=lambda x: x['image'])
        row_dict['frame_paths'] = row_dict[self.image_key].copy()
        row_dict['frame_distribution_path'] = self.frame_dist_path
        # new code ends here
        if from_uniform_adap:
            # Construct the extra frame path
            base_dir = os.path.dirname(row_dict['frame_paths'][0]['image'])
            extra_frame_path = os.path.join(base_dir, 'frame_00039.jpg')

            if os.path.exists(extra_frame_path):
                extra_frame_entry = {'image': extra_frame_path}
                row_dict['frame_paths'].append(extra_frame_entry)
                print(f"✅ Added extra frame for {video_id}: {extra_frame_path}")
            else:
                print(f"⚠️ frame_00039.jpg not found for {video_id}")



        # the stored prompts hardcode 4 frames ("Frame-1:<image>...Frame-4:<image>"); match the number of frames drawn
        _n_img = len(row_dict[self.image_key])
        for _m in row_dict[self.prompt_key]:
            if isinstance(_m.get("content"), str) and _m["content"].count("<image>") not in (0, _n_img):
                _m["content"] = re.sub(r"(?:Frame-\d+:<image>)+", "".join(f"Frame-{i + 1}:<image>" for i in range(_n_img)),
                                       _m["content"], count=1)

        messages = self._build_messages(row_dict)

        row_dict['frame_paths'] = row_dict[self.image_key].copy()
        row_dict['frame_distribution_path'] = self.frame_dist_path
        

        model_inputs = {}

        if self.processor is not None:
            row_dict, model_inputs, input_ids, attention_mask, raw_prompt = self.preprocessor(messages, row_dict)
        else:
            raw_prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            model_inputs = self.tokenizer(raw_prompt, return_tensors="pt", add_special_tokens=False)
            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")

        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if self.processor is not None and "Qwen2VLImageProcessor" in self.processor.image_processor.__class__.__name__:
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = [
                get_rope_index(
                    self.processor,
                    input_ids=input_ids[0],
                    image_grid_thw=model_inputs.get("image_grid_thw"),
                    video_grid_thw=model_inputs.get("video_grid_thw"),
                    second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                    attention_mask=attention_mask[0],
                )
            ]  # (1, 3, seq_len)

        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            if self.truncation == "left":
                raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]
            elif self.truncation == "right":
                raw_prompt_ids = raw_prompt_ids[: self.max_prompt_length]
            elif self.truncation == "middle":
                left_half = self.max_prompt_length // 2
                right_half = self.max_prompt_length - left_half
                raw_prompt_ids = raw_prompt_ids[:left_half] + raw_prompt_ids[-right_half:]
            elif self.truncation == "error":
                raise RuntimeError(f"Prompt length {len(raw_prompt_ids)} is longer than {self.max_prompt_length}.")

        row_dict["raw_prompt_ids"] = raw_prompt_ids
        # encode prompts without chat template
        if self.return_raw_chat:
            row_dict["raw_prompt"] = messages

        # get prompts with chat template
        if self.return_full_prompt:
            row_dict["full_prompts"] = raw_prompt  # array of strings

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        tools_kwargs = row_dict.get("extra_info", {}).get("tools_kwargs", {})
        interaction_kwargs = row_dict.get("extra_info", {}).get("interaction_kwargs", {})
        need_tools_kwargs = row_dict.get("extra_info", {}).get("need_tools_kwargs", self.need_tools_kwargs)
        if need_tools_kwargs and not tools_kwargs:
            logger.warning("tools_kwargs is empty for index {}, data source: {}", index, row_dict["data_source"])
        row_dict["index"] = index
        row_dict["tools_kwargs"] = tools_kwargs
        row_dict["interaction_kwargs"] = interaction_kwargs
        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if "dataframe" in state:
                del state["dataframe"]
            return state

        return self.__dict__.copy()