"""
Utilities for two-pass description-conditioned frame selection.

Pass 1: the policy generates a description of the visual evidence needed to
answer the question (text-only prompt).
Pass 2: frames are sampled from a distribution that blends
  - CLIP similarity between the generated description (+ question) and the
    precomputed frame embeddings, and
  - the multi-arm-bandit frame distribution,
then the policy answers with the selected frames plus its own description in
context. The description sequences are trained with the same GRPO reward as
their downstream answers.
"""

import re

import numpy as np
import torch

import verl.utils.torch_functional as verl_F
from verl.utils.model import compute_position_id_with_mask


# Prompt used in pass 1. The question block includes the answer choices; the
# instruction asks for evidence that discriminates between them rather than a
# description of a single option.
DESC_PROMPT_TEMPLATE = (
    "You will later answer a multiple choice question about a video. "
    "Do NOT answer the question now. Instead, imagine what would be visible in "
    "video frames that could answer it.\n"
    "{question_block}\n"
    "In 2-4 sentences, describe the concrete visual content (objects, on-screen "
    "text, diagrams, actions, scenes) that such frames would show, focusing on "
    "visual evidence that helps discriminate between the answer choices."
)

# Marker splitting the frame placeholders from the task instruction in the
# original answer prompt ("Frame-1:<image>... \nAnswer the following ...").
_ANSWER_INSTRUCTION_MARKER = "\nAnswer the following"

_MAX_DESC_CHARS = 800

# Media placeholder tokens must never reach a prompt from generated text or from
# a question block: preprocessors count these to align prompts with the images
# actually passed (InternVL rewrites every literal "<image>" to "<IMG_CONTEXT>"),
# so a stray one shifts the alignment and the processor raises IndexError.
_MEDIA_TOKEN_RE = re.compile(
    r"<\s*/?\s*(?:image|video|img|IMG_CONTEXT|IMG_START|IMG_END|vid|VID_CONTEXT)\s*>",
    re.IGNORECASE,
)


def strip_media_tokens(text: str) -> str:
    return _MEDIA_TOKEN_RE.sub(" ", text)


def extract_question_block(prompt_content: str) -> str:
    """Return the 'Question: ...\nChoices:\n...' part of an answer prompt."""
    idx = prompt_content.find("Question:")
    return prompt_content[idx:] if idx >= 0 else prompt_content


def extract_question_line(prompt_content: str) -> str:
    """Return just the question sentence (no choices) for CLIP embedding."""
    block = extract_question_block(prompt_content)
    cidx = block.find("\nChoices")
    line = block[:cidx] if cidx >= 0 else block
    return line.replace("Question:", "").strip()


def build_description_prompt(prompt_content: str) -> str:
    # pass 1 is text-only: no media tokens may survive into it (matters when the
    # "Question:" marker is missing and the whole prompt is used as fallback)
    question_block = strip_media_tokens(extract_question_block(prompt_content)).strip()
    return DESC_PROMPT_TEMPLATE.format(question_block=question_block)


def clean_description(text: str) -> str:
    """Normalize a generated description before CLIP embedding / re-prompting."""
    text = strip_media_tokens(text).strip()
    # drop chain-of-thought style prefixes the model sometimes emits
    text = re.sub(r"\s+", " ", text)
    if len(text) > _MAX_DESC_CHARS:
        text = text[:_MAX_DESC_CHARS]
    return text


def insert_description(prompt_content: str, description: str) -> str:
    """Insert the self-generated description between the frame placeholders and
    the answering instruction of the original prompt."""
    hint = (
        "\nBefore answering, here is a description you generated of the visual "
        f"evidence to look for in the frames:\n{description}\n"
    )
    idx = prompt_content.find(_ANSWER_INSTRUCTION_MARKER)
    if idx >= 0:
        return prompt_content[:idx] + hint + prompt_content[idx:]
    return prompt_content + hint


class FrameSelector:
    """Scores the candidate frames of a video against a generated description
    (and the question) with CLIP, blends the result with the bandit
    distribution, and samples frames without replacement."""

    def __init__(
        self,
        frame_emb_path: str,
        clip_model_name: str = "openai/clip-vit-base-patch32",
        alpha: float = 0.7,
        beta: float = 0.5,
        clip_temp: float = 0.02,
        device: str = "cpu",
    ):
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.clip_temp = float(clip_temp)
        self.device = device

        # {video_id: (n_frames, dim) L2-normalized float32}
        self.frame_embs = np.load(frame_emb_path, allow_pickle=True).item()
        self.clip_tokenizer = CLIPTokenizer.from_pretrained(clip_model_name)
        self.clip_text = CLIPTextModelWithProjection.from_pretrained(clip_model_name).to(device).eval()
        self._text_emb_cache = {}

    @torch.no_grad()
    def embed_texts(self, texts):
        inputs = self.clip_tokenizer(texts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(
            self.device
        )
        feats = self.clip_text(**inputs).text_embeds.float()
        feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        return feats.cpu().numpy()

    def _embed_cached(self, text):
        if text not in self._text_emb_cache:
            self._text_emb_cache[text] = self.embed_texts([text])[0]
        return self._text_emb_cache[text]

    @staticmethod
    def _softmax(x):
        x = x - x.max()
        e = np.exp(x)
        return e / e.sum()

    def frame_probs(self, video_id, question_line, description, bandit_prob):
        """Return the blended sampling distribution over the video's frames."""
        n = len(bandit_prob)
        frame_embs = self.frame_embs.get(video_id)
        if frame_embs is None or len(frame_embs) != n:
            if frame_embs is None:
                print(f"[two_pass] WARNING: no CLIP frame embeddings for video {video_id}, using bandit dist only")
            p_clip = np.ones(n, dtype=np.float64) / n
        else:
            q_emb = self._embed_cached(question_line)
            d_text = clean_description(description)
            d_emb = self.embed_texts([d_text])[0] if d_text else q_emb
            sims = self.alpha * (frame_embs @ d_emb) + (1.0 - self.alpha) * (frame_embs @ q_emb)
            p_clip = self._softmax(sims.astype(np.float64) / self.clip_temp)

        bandit = np.asarray(bandit_prob, dtype=np.float64)
        bandit = bandit / max(bandit.sum(), 1e-12)
        p = self.beta * p_clip + (1.0 - self.beta) * bandit
        return p / p.sum()

    def select(self, video_id, question_line, description, bandit_prob, n_frames=4):
        p = self.frame_probs(video_id, question_line, description, bandit_prob)
        idxs = np.random.choice(len(p), size=n_frames, replace=False, p=p)
        return sorted(int(i) for i in idxs)


class AnswerPromptBuilder:
    """Builds pass-2 multimodal rows (prompt + description + selected frames)
    the same way RLHFDataset.__getitem__ does, but on the driver."""

    def __init__(self, tokenizer, processor, image_key, max_prompt_length, truncation):
        from verl.utils.dataset.preprocessor import map_processor_to_preprocessor

        self.tokenizer = tokenizer
        self.processor = processor
        self.image_key = image_key
        self.max_prompt_length = max_prompt_length
        self.truncation = truncation
        self.preprocessor = map_processor_to_preprocessor(processor)(
            processor, image_key=image_key, video_key="videos"
        )

    @staticmethod
    def _content_to_segments(content: str):
        segments = re.split("(<image>|<video>)", content)
        segments = [s for s in segments if s != ""]
        content_list = []
        for segment in segments:
            if segment == "<image>":
                content_list.append({"type": "image"})
            elif segment == "<video>":
                content_list.append({"type": "video"})
            else:
                content_list.append({"type": "text", "text": segment})
        return content_list

    def build_row(self, prompt_content: str, description: str, image_dicts):
        content = insert_description(prompt_content, clean_description(description))

        # the number of media placeholders must match the images passed, or the
        # processor fails while aligning them (transformers raises IndexError)
        n_placeholders = content.count("<image>") + content.count("<video>")
        if n_placeholders != len(image_dicts):
            raise ValueError(
                f"two-pass prompt has {n_placeholders} media placeholders but "
                f"{len(image_dicts)} images were selected. Prompt: {content[:300]!r}"
            )

        messages = [{"role": "user", "content": self._content_to_segments(content)}]

        row = {self.image_key: [dict(d) for d in image_dicts]}
        row, model_inputs, input_ids, attention_mask, raw_prompt = self.preprocessor(messages, row)

        truncation = self.truncation
        if truncation == "error" and input_ids.shape[-1] > self.max_prompt_length:
            print(
                f"[two_pass] WARNING: pass-2 prompt length {input_ids.shape[-1]} > "
                f"{self.max_prompt_length}, left-truncating"
            )
            truncation = "left"
        input_ids, attention_mask = verl_F.postprocess_data(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=truncation,
        )

        if self.processor is not None and "Qwen2VLImageProcessor" in self.processor.image_processor.__class__.__name__:
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                image_grid_thw=model_inputs.get("image_grid_thw"),
                video_grid_thw=model_inputs.get("video_grid_thw"),
                second_per_grid_ts=model_inputs.get("second_per_grid_ts"),
                attention_mask=attention_mask[0],
            )
        else:
            position_ids = compute_position_id_with_mask(attention_mask)[0]

        raw_prompt_ids = self.tokenizer.encode(raw_prompt, add_special_tokens=False)
        if len(raw_prompt_ids) > self.max_prompt_length:
            raw_prompt_ids = raw_prompt_ids[-self.max_prompt_length :]

        return {
            "input_ids": input_ids[0],
            "attention_mask": attention_mask[0],
            "position_ids": position_ids,
            "raw_prompt_ids": raw_prompt_ids,
            "multi_modal_data": row["multi_modal_data"],
            "multi_modal_inputs": row["multi_modal_inputs"],
        }

    def build_batch(self, prompt_contents, descriptions, image_dicts_list):
        from verl.protocol import DataProto
        from verl.utils.dataset.rl_dataset import collate_fn

        rows = [
            self.build_row(c, d, imgs)
            for c, d, imgs in zip(prompt_contents, descriptions, image_dicts_list)
        ]
        return DataProto.from_single_dict(collate_fn(rows))
