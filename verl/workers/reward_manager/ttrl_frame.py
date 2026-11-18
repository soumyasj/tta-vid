# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

from collections import defaultdict

import numpy as np
import torch

from verl import DataProto
from verl.utils.reward_score.ttrl.auto_verify import auto_verify
from verl.utils.reward_score.ttrl.ttt_metrics import (
    post_test_time_train_metrics, test_time_train_metrics)

BANDIT_CONFIG = {
    "eta": 3.0,
    "clip_adv": 0.4,
    "decay": 0.01,
    "neighbor_sigma": 2.0,
    "neighbor_alpha": 0.5,
    "baseline": "mean",
}

# def _gaussian_kernel1d(sigma: float, radius: int | None = None) -> np.ndarray:
#     if sigma <= 0:
#         raise ValueError("sigma must be > 0 for Gaussian kernel")
#     if radius is None:
#         radius = int(np.ceil(3 * sigma))
#     x = np.arange(-radius, radius + 1, dtype=np.float64)
#     kernel = np.exp(-0.5 * (x / sigma) ** 2)
#     kernel /= max(kernel.sum(), 1e-12)
#     return kernel

def is_main_process():
    try:
        import torch.distributed as dist
        return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0
    except Exception:
        return True

# def update_frames_distribution(current_dist, previous_dist, reward, frame_idxs):
#     # to-do's: normalize the rewards before update

#     # current_dist[frame_idxs] = previous_dist[frame_idxs] + (previous_dist[frame_idxs] * reward)

#     current_dist[frame_idxs] = previous_dist[frame_idxs] * (1 + reward) # Basic reward with just scaling current distribution based on the reward
#     # breakpoint()

#     return current_dist




def update_frames_distribution_armbandit_with_baseline(current_dist, reward, frame_idxs, baseline_reward):
    # to-do's: normalize the rewards before update

    # current_dist[frame_idxs] = previous_dist[frame_idxs] + (previous_dist[frame_idxs] * reward)

    # current_dist[frame_idxs] = previous_dist[frame_idxs] * (1 + reward) # Basic reward with just scaling current distribution based on the reward
    # breakpoint()

    #steps:
    # 1. np.log of the current and the previous distribution: so that they are in the log space
    # 2. new_weights = old_weights * exp((eta*reward)/K); K=40 (number of frames); eta=3.0
    # 3. normalize the new_weights 

    log_current_dist = np.log(current_dist + 1e-12)
    
    eta = BANDIT_CONFIG['eta']
    K = len(current_dist)

    # log_current_dist[frame_idxs] = log_previous_dist[frame_idxs] + (eta * reward) / K

    # log_current_dist[frame_idxs] = log_current_dist[frame_idxs] + (eta * (reward - baseline_reward)) / K

    log_current_dist[frame_idxs] = log_current_dist[frame_idxs] + (eta * (reward - baseline_reward))

    current_dist = np.exp(log_current_dist)

    current_dist = current_dist / current_dist.sum()

    return current_dist



# def compute_frame_importance_distribution(frame_paths, batched_rewards, n_votes_per_prompt, current_epoch, frame_dist_path):
#     # Load frame sampling distribution along with current epoch
#     frame_dist = np.load(frame_dist_path, allow_pickle=True).item()
#     current_epoch_idx = current_epoch[0].item()
#     try:
#         video_id = frame_paths[0][0]['image'].split('/')[-2] #for all other datasets
        
        
#         # Get previous epoch distribution
#         previous_epoch_frame_dist = frame_dist[video_id][max(0, current_epoch_idx - 1)]
#     except:
#         video_id = frame_paths[0][0]['image'].split('/')[-3] + '/' + frame_paths[0][0]['image'].split('/')[-2] # for mmvu dataset
#         # current_epoch_idx = current_epoch[0].item()
        
#         # Get previous epoch distribution
#         previous_epoch_frame_dist = frame_dist[video_id][max(0, current_epoch_idx - 1)]
    

#     current_epoch_frame_dist = previous_epoch_frame_dist.copy()

#     baseline_reward = np.mean(batched_rewards)
#     for i in range(len(batched_rewards)):
#         reward = batched_rewards[i]
#         batched_frame_paths = [x['image'] for x in frame_paths[i]]
#         frame_idxs = [int(x.split('/')[-1].split('_')[-1].split('.jpg')[0]) - 1 for x in batched_frame_paths]
        


#         current_epoch_frame_dist = update_frames_distribution_armbandit_with_baseline(current_epoch_frame_dist, reward, frame_idxs, baseline_reward)

        
#     frame_dist[video_id].append(current_epoch_frame_dist)


#     np.save(frame_dist_path, frame_dist)


# ...existing code...
def compute_frame_importance_distribution(frame_paths, batched_rewards, n_votes_per_prompt, current_epoch, frame_dist_path, frame_idx_offset=-1, frame_idxs_list=None):
    # Load frame sampling distribution along with current epoch
    frame_dist = np.load(frame_dist_path, allow_pickle=True).item()

    # Robust epoch index extraction
    try:
        if isinstance(current_epoch, torch.Tensor):
            current_epoch_idx = int(current_epoch.view(-1)[0].item())
        elif isinstance(current_epoch, (list, tuple, np.ndarray)):
            current_epoch_idx = int(np.array(current_epoch).ravel()[0])
        else:
            current_epoch_idx = int(current_epoch)
    except Exception:
        current_epoch_idx = current_epoch[0].item()

    # Resolve video id (two dataset directory patterns)
    try:
        video_id = frame_paths[0][0]['image'].split('/')[-2]  # typical
        dist_list = frame_dist[video_id] 
    except Exception:
        video_id = frame_paths[0][0]['image'].split('/')[-3] + '/' + frame_paths[0][0]['image'].split('/')[-2]  # mmvu
        dist_list = frame_dist[video_id] 

    # dist_list = frame_dist[video_id]  # list of per-epoch distributions
    assert len(dist_list) >= 1, "Expected at least one initial distribution per video_id"

    # We keep index 0 as the seed. Epoch e writes/updates slot e+1.
    epoch_slot_idx = current_epoch_idx + 1

    # Determine the starting distribution to update:
    # - If this epoch's slot already exists, update it in-place.
    # - Else, copy from the latest available distribution (previous epoch or seed) and append.
    if epoch_slot_idx < len(dist_list):
        current_epoch_frame_dist = dist_list[epoch_slot_idx]
        is_new_epoch = False
    else:
        previous_epoch_frame_dist = dist_list[-1]
        current_epoch_frame_dist = previous_epoch_frame_dist.copy()
        is_new_epoch = True

    baseline_reward = float(np.mean(batched_rewards))
    for i in range(len(batched_rewards)):
        reward = batched_rewards[i]
        if frame_idxs_list is not None:
            # positional arm indices passed straight from the frame selector —
            # immune to 0-based vs 1-based frame filename conventions
            frame_idxs = [int(j) for j in frame_idxs_list[i]]
        else:
            batched_frame_paths = [x['image'] for x in frame_paths[i]]
            frame_idxs = [
                int(x.split('/')[-1].split('_')[-1].split('.jpg')[0]) + frame_idx_offset
                for x in batched_frame_paths
            ]
        current_epoch_frame_dist = update_frames_distribution_armbandit_with_baseline(
            current_epoch_frame_dist, reward, frame_idxs, baseline_reward
        )

    # Store back
    if is_new_epoch:
        dist_list.append(current_epoch_frame_dist)
    else:
        dist_list[epoch_slot_idx] = current_epoch_frame_dist

    frame_dist[video_id] = dist_list
    np.save(frame_dist_path, frame_dist)
# ...existing code...


class TTRLRewardManager:
    """The reward manager."""

    def __init__(self, tokenizer, num_examine, reward_fn_key="data_source", compute_score=None, n_votes_per_prompt=1, n_samples_per_prompt=1, mode="eval", eval_n_samples=1, gt_reward=False, majority_reward=False) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine  # the number of batches of decoded responses to print to the console
        self.reward_fn_key = reward_fn_key
        self.n_votes_per_prompt = n_votes_per_prompt
        self.n_samples_per_prompt = n_samples_per_prompt
        self.gt_reward = gt_reward  # oracle ablation: train on correct/incorrect instead of the vote
        self.majority_reward = majority_reward  # TTRL baseline: 0/1 match with the majority vote instead of the TTRV frequency reward
        # self.frame_dist_path = '<frame_dist>.npy'
        self.mode = mode
        self.eval_n_samples = eval_n_samples
        assert n_votes_per_prompt >= n_samples_per_prompt, f"For TTRL settings, n_votes_per_prompt {n_votes_per_prompt} should be greater than or equal to n_samples_per_prompt {n_samples_per_prompt}"

        print(f"TTRLRewardManager initialized with n_votes_per_prompt {n_votes_per_prompt}, n_samples_per_prompt {n_samples_per_prompt}, eval_n_samples {eval_n_samples}")


    def _data_source_to_task(self, data_source):
        if data_source in ["MATH-TTT", "AIME-TTT", "AMC-TTT","data/AIME-TTT"]:
            return "math"
        elif data_source in ["GPQA-TTT"]:
            return "gpqa"
        elif data_source in ["OPENQA-TTT"]:
            return "openended"
        elif data_source in ["bbox"]:
            return "bbox"
        else:
            raise NotImplementedError(f"Data source {data_source} is not supported for TTRLRewardManager")

    def compute_post_ttrl_metrics(self, data: DataProto):
        """
        Compute post TTRL metrics for the given data.
        """
        assert len(data) % self.n_samples_per_prompt == 0, f"Length of data {len(data)} should be divisible by n_votes_per_prompt {self.n_samples_per_prompt}"
        prompt_num = len(data) // self.n_samples_per_prompt

        post_ttrl_info = {}
        post_ttrl_metrics_list = defaultdict(list)

        global_group_vote_rewards = []
        global_group_pred_outputs = []
        global_group_labels = []
        global_group_extra_info = []

 

        for i in range(len(data)):
            task = None
            data_item = data[i]
            prompt_idx = data_item.batch["prompts"]
            prompt_length = prompt_idx.shape[-1]
            valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
            valid_prompt_idx = prompt_idx[-valid_prompt_length:]
            response_idx = data_item.batch["responses"]
            valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
            valid_response_idx = response_idx[:valid_response_length]
            prompt_str = self.tokenizer.decode(valid_prompt_idx, skip_special_tokens=False)
            response_str = self.tokenizer.decode(valid_response_idx, skip_special_tokens=False)
            ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source = data_item.non_tensor_batch[self.reward_fn_key]
            vote_reward = data_item.batch["acc"]
            extra_info = data_item.non_tensor_batch["extra_info"]
            if task is None:
                task = self._data_source_to_task(data_source)
            else:
                if task != self._data_source_to_task(data_source):
                    raise NotImplementedError(f"Non consistent task {task} and {self._data_source_to_task(data_source)} for TTRLRewardManager")

            
            global_group_labels.append(ground_truth)
            global_group_pred_outputs.append(response_str)
            global_group_vote_rewards.append(vote_reward)
            global_group_extra_info.append(extra_info)

        post_ttrl_metrics = post_test_time_train_metrics(global_group_pred_outputs, global_group_labels, global_group_vote_rewards, task=task, extra_info=global_group_extra_info)
        for k, v in post_ttrl_metrics.items():
            post_ttrl_metrics_list[k].append(v)

        # for prompt_i in range(prompt_num):
        #         group_vote_rewards = []
        #         group_pred_outputs = []
        #         group_labels = []
        #         group_extra_info = []
        #         task = None

        #         for i in range(self.n_samples_per_prompt):
        #             data_item = data[prompt_i * self.n_samples_per_prompt + i]
        #             prompt_idx = data_item.batch["prompts"]
        #             prompt_length = prompt_idx.shape[-1]
        #             valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
        #             valid_prompt_idx = prompt_idx[-valid_prompt_length:]
        #             response_idx = data_item.batch["responses"]
        #             valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
        #             valid_response_idx = response_idx[:valid_response_length]
        #             prompt_str = self.tokenizer.decode(valid_prompt_idx, skip_special_tokens=False)
        #             response_str = self.tokenizer.decode(valid_response_idx, skip_special_tokens=False)
        #             ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
        #             data_source = data_item.non_tensor_batch[self.reward_fn_key]
        #             vote_reward = data_item.batch["acc"]
        #             extra_info = data_item.non_tensor_batch["extra_info"]
        #             if task is None:
        #                 task = self._data_source_to_task(data_source)
        #             else:
        #                 if task != self._data_source_to_task(data_source):
        #                     raise NotImplementedError(f"Non consistent task {task} and {self._data_source_to_task(data_source)} for TTRLRewardManager")

                    
        #             group_labels.append(ground_truth)
        #             group_pred_outputs.append(response_str)
        #             group_vote_rewards.append(vote_reward)
        #             group_extra_info.append(extra_info)
                
        #         post_ttrl_metrics = post_test_time_train_metrics(group_pred_outputs, group_labels, group_vote_rewards, task=task, extra_info=group_extra_info)
        #         for k, v in post_ttrl_metrics.items():
        #             post_ttrl_metrics_list[k].append(v)
        #         # breakpoint()


        for k, v in post_ttrl_metrics_list.items():
            if isinstance(v, list):
                v = np.mean(v)
                print(f"[{k}]", v)
                post_ttrl_info[k] = v
        return post_ttrl_info

    def _compute_ttrl_reward(self, data: DataProto):

            # BS = 2 - samples
            #     2 rollouts per sample

            # reward_p = 4 samples


            # BS = 4
            #     Mini bs = 2
            #         2 rollouts per sample
            #     Mini bs = 2
            #         2 rollouts per sample
            # Batch with different videos

            # Add batch counter as instance variable in __init__
            # Then in _compute_ttrl_reward, add:
            # print(f"\n{'='*80}")
            # print(f"[BATCH DEBUG] Batch #{self.batch_counter}")
            # print(f"  Batch size: {len(data)}")
            # for i in range(len(data)):
            #     data_item = data[i]
            #     index = data_item.non_tensor_batch.get("index", "N/A")
            #     images = data_item.non_tensor_batch.get("images", [])
            #     frame_paths = [img.get('image', 'N/A') for img in images] if images else []
            #     print(f"  Sample {i}: dataset_index={index}, frames={frame_paths}")
            # print(f"{'='*80}\n")
            # self.batch_counter += 1

            reward_extra_info = defaultdict(list)
            ttrl_info = {}
            
            assert len(data) % self.n_votes_per_prompt == 0, f"Length of data {len(data)} should be divisible by n_votes_per_prompt {self.n_votes_per_prompt}"
            
            prompt_num = len(data) // self.n_votes_per_prompt # =2

            #len(data) == 2 (bs=2, nvotes=2, nsamples=2)

            reward_tensor = torch.zeros_like(data.batch["responses"][:prompt_num*self.n_samples_per_prompt], dtype=torch.float32)

            already_print_data_sources = {}

            all_ttrl_metrics = defaultdict(list)

            
            global_group_pred_outputs = []
            global_group_labels = []
            global_group_extra_info = []

            for i in range(len(data)): # for each batch (prompt_num==2)
                group_pred_outputs = [] # len(group_pred_outputs) == 2 (full answer string)
                group_labels = [] # len(group_labels) == 2 (ground truth)
                group_extra_info = [] # not needed?
                task = None

                # for i in range(self.n_votes_per_prompt):
                data_item = data[i]
                prompt_idx = data_item.batch["prompts"]
                prompt_length = prompt_idx.shape[-1]
                valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
                valid_prompt_idx = prompt_idx[-valid_prompt_length:]
                response_idx = data_item.batch["responses"]
                valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
                valid_response_idx = response_idx[:valid_response_length]

                prompt_str = self.tokenizer.decode(valid_prompt_idx, skip_special_tokens=False)
                response_str = self.tokenizer.decode(valid_response_idx, skip_special_tokens=False)
                ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
                data_source = data_item.non_tensor_batch[self.reward_fn_key]
                extra_info = data_item.non_tensor_batch["extra_info"]
                if task is None:
                    task = self._data_source_to_task(data_source)
                else:
                    if task != self._data_source_to_task(data_source):
                        raise NotImplementedError(f"Non consistent task {task} and {self._data_source_to_task(data_source)} for TTRLRewardManager")

                # group_labels.append(ground_truth)
                # group_pred_outputs.append(response_str)
                # group_extra_info.append(extra_info)
                
                global_group_labels.append(ground_truth)
                global_group_pred_outputs.append(response_str)
                global_group_extra_info.append(extra_info)

                # To-Do: 1. get batch info, 2. change test_time_train_metrics (along with the confidence -- if possible)
                
                # print(group_pred_outputs)
                # print(group_labels)
                # exit()
                # rewards, ttrl_metrics = test_time_train_metrics(group_pred_outputs, group_labels, task=task, extra_info=group_extra_info)
            
            rewards, ttrl_metrics = test_time_train_metrics(global_group_pred_outputs, global_group_labels, task=task, extra_info=global_group_extra_info, gt_reward=self.gt_reward, majority_reward=self.majority_reward) # Will return rewards for all samples (full batch)
            # breakpoint()

            # 1. Batch the rewards based on n_votes_per_prompt
            def test(ar):
                return np.mean(ar)

            
            batched_rewards = np.apply_along_axis(test, 1, np.array(rewards).reshape(-1, self.n_votes_per_prompt))
            # 2. compute frame importance wrt frames and batched reward with current epoch
            frame_paths_entry = data.batch['frame_paths']
            if len(frame_paths_entry) == len(data):
                # two-pass mode: every rollout selected its own frame set, so update
                # the bandit with per-rollout rewards, using the positional arm
                # indices from the frame selector (robust to 0-based vs 1-based
                # frame filename conventions across datasets).
                try:
                    frame_idxs_list = data.batch['frame_arm_idxs']
                except KeyError:
                    frame_idxs_list = None
                compute_frame_importance_distribution(frame_paths_entry, np.array(rewards, dtype=np.float64), self.n_votes_per_prompt, data.batch['current_epoch'], data.non_tensor_batch['frame_distribution_path'][0], frame_idx_offset=0, frame_idxs_list=frame_idxs_list)
            elif "uid" in data.non_tensor_batch and "frame_paths" in data.non_tensor_batch:
                # single-pass: group rollout rows into copies by `uid` (one uid per copy, assigned before
                # the rollout repeat). The trainer's _balance_batch has already reordered the rows, so
                # reshape(-1, n_votes) would NOT line up with the copies' frame sets. Each row carries its
                # own copy's frame_paths, so the copy reward is paired with the frames that copy really saw.
                # Arms are credited by frame POSITION (`frame_arm_idxs`, recorded by the dataset when it
                # sampled), not by "filename number - 1", which was off by one for 0-based frame names
                # (longvbench, scivideobench, videommmu: frame_0000 -> arm -1 == arm 39).
                has_arms = "frame_arm_idxs" in data.non_tensor_batch
                copy_rewards, copy_fps, copy_arms = {}, {}, {}
                for i, u in enumerate(data.non_tensor_batch["uid"]):
                    copy_rewards.setdefault(u, []).append(rewards[i])
                    copy_fps.setdefault(u, data.non_tensor_batch["frame_paths"][i])
                    if has_arms:
                        copy_arms.setdefault(u, data.non_tensor_batch["frame_arm_idxs"][i])
                copies = list(copy_rewards)
                copy_batched_rewards = np.array([np.mean(copy_rewards[u]) for u in copies], dtype=np.float64)
                compute_frame_importance_distribution(
                    [copy_fps[u] for u in copies], copy_batched_rewards, self.n_votes_per_prompt,
                    data.batch['current_epoch'], data.non_tensor_batch['frame_distribution_path'][0],
                    frame_idxs_list=[copy_arms[u] for u in copies] if has_arms else None)
            else:
                compute_frame_importance_distribution(frame_paths_entry, batched_rewards, self.n_votes_per_prompt, data.batch['current_epoch'], data.non_tensor_batch['frame_distribution_path'][0])
            
            for k, v in ttrl_metrics.items(): #for full
                all_ttrl_metrics[k].append(v)
            
            scores = [0.0 for _ in range(len(data))] #len(scores) == 4

            # Every kept row gets its OWN reward at its OWN last response token. (Before: only rows
            # 0..n_samples-1 were written, all at the last row's response length.) reward_tensor rows
            # must match the rows the trainer keeps in _select_top_k_per_prompt: the first n_samples
            # of every n_votes block (all rows when n_votes == n_samples).
            keep_rows = [g * self.n_votes_per_prompt + j for g in range(prompt_num) for j in range(self.n_samples_per_prompt)]
            for out_i, i in enumerate(keep_rows):
                row_vlen = int(data[i].batch["attention_mask"][prompt_length:].sum())
                reward_tensor[out_i, row_vlen - 1] = rewards[i]

            for i in range(len(data)):
                scores[i] = rewards[i]

                if data_source not in already_print_data_sources:
                    already_print_data_sources[data_source] = 0

                if already_print_data_sources[data_source] < self.num_examine:
                    already_print_data_sources[data_source] += 1
                    print("[prompt]", prompt_str)
                    print("[response]", response_str)
                    print("[score]", rewards[i])


            data.batch["acc"] = torch.tensor(scores, dtype=torch.float32, device=data.batch["prompts"].device)
            
            for k, v in all_ttrl_metrics.items():
                if isinstance(v, list):
                    v = np.mean(v)
                    print(f"[{k}]", v)
                    ttrl_info[k] = v
            return reward_tensor, reward_extra_info, ttrl_info

    def _compute_eval_reward(self, data: DataProto):

            reward_extra_info = defaultdict(list)
            ttrl_info = {}

            reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
            group_pred_outputs = []
            group_labels = []
            group_extra_info = []
            already_print_data_sources = {}
            task = None
            for i in range(len(data)):
                data_item = data[i]
                prompt_idx = data_item.batch["prompts"]
                prompt_length = prompt_idx.shape[-1]
                valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
                valid_prompt_idx = prompt_idx[-valid_prompt_length:]
                response_idx = data_item.batch["responses"]
                valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
                valid_response_idx = response_idx[:valid_response_length]

                prompt_str = self.tokenizer.decode(valid_prompt_idx, skip_special_tokens=False)
                response_str = self.tokenizer.decode(valid_response_idx, skip_special_tokens=False)
                ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
                data_source = data_item.non_tensor_batch[self.reward_fn_key]
                extra_info = data_item.non_tensor_batch["extra_info"]
                
                group_labels.append(ground_truth)
                group_pred_outputs.append(response_str)
                group_extra_info.append(extra_info)

                if data_source not in already_print_data_sources:
                        already_print_data_sources[data_source] = 0

                if already_print_data_sources[data_source] < self.num_examine:
                        already_print_data_sources[data_source] += 1
                        print("[prompt]", prompt_str)
                        print("[response]", response_str)
                if task is None:
                    task = self._data_source_to_task(data_source)
                else:
                    if task != self._data_source_to_task(data_source):
                        raise NotImplementedError(f"Non consistent task {task} and {self._data_source_to_task(data_source)} for TTRLRewardManager")
            

            rewards, verify_extra_info = auto_verify(task, group_pred_outputs, group_labels, extra_info=group_extra_info)

            for k, v in verify_extra_info.items():
                if isinstance(v, list):
                    reward_extra_info[k] += v

            for i in range(len(data)):
                reward_tensor[i, valid_response_length - 1] = rewards[i]

            # Compute TTRL metrics
            all_ttrl_metrics = defaultdict(list)
            prompt_num = len(data) // self.eval_n_samples
            for prompt_i in range(prompt_num):
                group_pred_outputs_ttrl = []
                group_labels_ttrl = []
                group_extra_info_ttrl = []
                task = None

                for i in range(self.eval_n_samples):
                    data_item = data[prompt_i * self.eval_n_samples + i]
                    prompt_idx = data_item.batch["prompts"]
                    prompt_length = prompt_idx.shape[-1]
                    valid_prompt_length = data_item.batch["attention_mask"][:prompt_length].sum()
                    valid_prompt_idx = prompt_idx[-valid_prompt_length:]
                    response_idx = data_item.batch["responses"]
                    valid_response_length = data_item.batch["attention_mask"][prompt_length:].sum()
                    valid_response_idx = response_idx[:valid_response_length]

                    prompt_str = self.tokenizer.decode(valid_prompt_idx, skip_special_tokens=False)
                    response_str = self.tokenizer.decode(valid_response_idx, skip_special_tokens=False)
                    ground_truth = data_item.non_tensor_batch["reward_model"]["ground_truth"]
                    data_source = data_item.non_tensor_batch[self.reward_fn_key]
                    extra_info = data_item.non_tensor_batch["extra_info"]
                    if task is None:
                        task = self._data_source_to_task(data_source)
                    else:
                        if task != self._data_source_to_task(data_source):
                            raise NotImplementedError(f"Non consistent task {task} and {self._data_source_to_task(data_source)} for TTRLRewardManager")

                    group_labels_ttrl.append(ground_truth)
                    group_pred_outputs_ttrl.append(response_str)
                    group_extra_info_ttrl.append(extra_info)
                
                _, ttrl_metrics = test_time_train_metrics(group_pred_outputs_ttrl, group_labels_ttrl, task=task, extra_info=group_extra_info_ttrl)
                for k, v in ttrl_metrics.items():
                    all_ttrl_metrics[k].append(v)
            
            for k, v in all_ttrl_metrics.items():
                if isinstance(v, list):
                    v = np.mean(v)
                    print(f"[{k}]", v)
                    ttrl_info[k] = v
            
            return reward_tensor, reward_extra_info, ttrl_info

    def __call__(self, data: DataProto, return_dict=False):

        if self.mode == "train":
            # print("train reward")
            reward_tensor, reward_extra_info, ttrl_info = self._compute_ttrl_reward(data)
        elif self.mode == "eval":
            # print("eval reward")
            reward_tensor, reward_extra_info, ttrl_info = self._compute_eval_reward(data)
        else:
            raise NotImplementedError(f"Mode {self.mode} is not supported for TTRLRewardManager")

        if return_dict:
            return {
                    "reward_tensor": reward_tensor,
                    "reward_extra_info": reward_extra_info,
                    "ttrl_info": ttrl_info,
                }
        else:
            return reward_tensor