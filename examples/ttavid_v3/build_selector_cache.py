"""
Frozen CLIP features for the learnable frame selector (verl/trainer/ppo/frame_selector.py).

For every row of the given parquet files: CLIP ViT-B/32 image embeddings of all its frames
(L2-normalised, same as Video-R2/data_filter/code/frame_selector/embed_clip.py) and the text
embedding of its question (frame_selector.question_text, so keys match what the dataset looks up).

Output (torch.save):
  {"videos": {video_id: {"paths": [N], "emb": fp16 [N,512]}},
   "questions": {question_text: fp16 [512]},
   "meta": {...}}

Usage: python build_selector_cache.py <out.pt> <a.parquet> [<b.parquet> ...]
"""
import os
import sys

import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root
from verl.trainer.ppo.frame_selector import question_text, video_id_of  # noqa: E402

MODEL = "openai/clip-vit-base-patch32"


def main():
    out, parquets = sys.argv[1], sys.argv[2:]
    from transformers import CLIPModel, CLIPProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL).to(dev).eval()
    proc = CLIPProcessor.from_pretrained(MODEL)

    videos, qtexts = {}, set()
    for pq in parquets:
        for _, row in pd.read_parquet(pq).iterrows():
            paths = [x["image"] for x in row["images"]]
            vid = video_id_of(paths[0])
            if vid in videos and videos[vid]["paths"] != paths:
                raise ValueError(f"video_id collision with different frames: {vid}")
            videos[vid] = {"paths": paths}
            qtexts.add(question_text(list(row["prompt"])))

    with torch.no_grad():
        for i, (vid, v) in enumerate(sorted(videos.items())):
            px = proc(images=[Image.open(p).convert("RGB") for p in v["paths"]], return_tensors="pt")["pixel_values"]
            f = model.get_image_features(pixel_values=px.to(dev)).float()
            v["emb"] = (f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)).half().cpu()
            if i % 20 == 0:
                print(f"  videos {i + 1}/{len(videos)}", flush=True)
        qlist = sorted(qtexts)
        questions = {}
        for i in range(0, len(qlist), 128):
            t = proc(text=qlist[i:i + 128], return_tensors="pt", padding=True, truncation=True, max_length=77).to(dev)
            f = model.get_text_features(**t).float()
            for q, e in zip(qlist[i:i + 128], (f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)).half().cpu()):
                questions[q] = e

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save({"videos": videos, "questions": questions,
                "meta": {"clip_model": MODEL, "parquets": parquets}}, out)
    print(f"saved {out}: {len(videos)} videos, {len(questions)} questions")


if __name__ == "__main__":
    main()
