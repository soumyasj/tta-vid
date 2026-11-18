"""
Initial (epoch-0) frame distribution for a TTAVid v3 subset.

CLIP openai/clip-vit-base-patch32 question-frame similarity, mean over the questions
of a video, clip>=0, +eps, normalise. Computed directly from the subset parquet
(columns `images` = [{"image": <frame path>}, ...] and `prompt` = chat list).

Output: <out.npy>   {video_key: [np.ndarray(n_frames,)]}   (key = frame folder, as rl_dataset.py expects)

Usage: python create_frame_dist_v3.py <out.npy> <subset.parquet> [uniform]
       uniform: no CLIP, every frame of every video equally likely
"""
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd


def question_text(prompt):
    """Text after 'Question:' in the user turn (same rule as verl/trainer/ppo/frame_selector.py)."""
    if not isinstance(prompt, str):
        prompt = " ".join(m["content"] for m in prompt if m.get("role", "user") == "user")
    for line in prompt.split("\n"):
        if line.strip().startswith("Question:"):
            return line.strip()[len("Question:"):].strip()
    return prompt


def records(parquet):
    for _, row in pd.read_parquet(parquet).iterrows():
        yield [x["image"] for x in row["images"]], question_text(list(row["prompt"]))


def main():
    out, parquet = sys.argv[1], sys.argv[2]
    # Always regenerated: the bandit writes per-epoch updates into this file during
    # training, so an existing file from an earlier run must not be reused.
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)

    if len(sys.argv) > 3 and sys.argv[3] == "uniform":
        dist = {}
        for paths, _ in records(parquet):
            dist[paths[0].split("/")[-2]] = [np.full(len(paths), 1.0 / len(paths), dtype=np.float32)]
        np.save(out, dist)
        print(f"saved {out} ({len(dist)} videos, uniform)")
        return

    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    scores = defaultdict(list)  # video_key -> list of (n_frames,) arrays
    for paths, question in records(parquet):
        imgs = [Image.open(p).convert("RGB") for p in paths]
        inp = proc(text=[question], images=imgs, return_tensors="pt", padding=True, truncation=True).to(dev)
        with torch.no_grad():
            o = model(**inp)
        im = o.image_embeds / o.image_embeds.norm(dim=-1, keepdim=True)
        tx = o.text_embeds / o.text_embeds.norm(dim=-1, keepdim=True)
        scores[paths[0].split("/")[-2]].append((im @ tx.T).squeeze(-1).float().cpu().numpy())

    dist = {}
    for vk, arrs in scores.items():
        s = np.clip(np.mean(np.stack(arrs), 0), 0.0, None).astype(np.float32) + np.float32(1e-8)
        dist[vk] = [s / s.sum()]
    np.save(out, dist)
    print(f"saved {out} ({len(dist)} videos)")


if __name__ == "__main__":
    main()
