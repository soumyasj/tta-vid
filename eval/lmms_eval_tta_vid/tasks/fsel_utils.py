"""Learned-frame-selector input for the tta_vid tasks (tasks/*_fsel.yaml).

Same as the *_frames tasks (TTRVid's 40 JPEGs per video, 'Frame-k:<image>' labels, same prompts and
scoring, see frames_utils.py), except WHICH frames are shown: instead of N evenly spaced frames, the
TTAVid v3 learned selector (verl/trainer/ppo/frame_selector.py, trained online with the TTRL rewards)
scores all 40 frames of the video for this question,

    p_theta(i) = softmax_i( (g([F_i, q, F_i*q, F_i.q, Fourier(t_i)]) + w_clip * F_i.q) / T )

with F_i / q the CLIP ViT-B/32 image / question embeddings (exactly as build_selector_cache.py: CLIPProcessor,
L2-normalised, stored as fp16), and N = TTA_NFRAMES frames are taken:
    TTA_FSEL_MODE=topk    the N most probable frames, in temporal order (deterministic; default)
    TTA_FSEL_MODE=sample  N frames drawn without replacement from (1-0.05) p + 0.05/40, as in training
                          (seeded by TTA_FSEL_SEED and the question, so reruns are identical)
    TTA_FSEL_MODE=random  N frames drawn uniformly at random (same seeding): the baseline for 'sample'

Env (set by tta_vid/run.sh, INPUT=fsel):
    TTA_FSEL_CKPT   selector state (.selector.pt / .selector.epK.pt); "prior" = untrained selector = CLIP prior
                    softmax(50 F.q)
    TTA_FSEL_CACHE  dir for per-video CLIP frame embeddings (reused across runs)
    TTA_FSEL_LOG    optional jsonl: one line per question with the chosen frames and p_theta
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_HERE = Path(__file__).resolve().parent
_VERL = Path("/mnt/lustre/work/kuehne/kqr828/WorkSpace/EduVideo/TTRVid/verl")
CLIP_MODEL = "openai/clip-vit-base-patch32"


def _load_module(name, path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FU = _load_module("tta_vid_frames_utils", _HERE / "frames_utils.py")
# the training code itself (model + question_text), so eval scores frames exactly like the trainer did
FS = _load_module("ttrvid_frame_selector", _VERL / "verl/trainer/ppo/frame_selector.py")

# question text the selector was trained with = frame_selector.question_text(<training prompt>): the first line
# after 'Question:' in the TTRVid parquet prompt, whose question is the dataset's raw question field. Same
# function here, so multi-line questions (VideoMMMU lists) are cut exactly as in training.
def _q(doc):
    return FS.question_text("Question: " + str(doc["question"]))


QUESTION = {
    "videomme": _q,
    "longvideobench": _q,
    "videommmu": _q,
}


class _Selector:
    def __init__(self):
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.clip = self.proc = None
        self.cache_dir = Path(os.getenv("TTA_FSEL_CACHE", str(_HERE.parent / "fsel_cache")))
        ckpt = os.getenv("TTA_FSEL_CKPT", "")
        if not ckpt:
            raise RuntimeError("TTA_FSEL_CKPT is not set (selector .pt, or 'prior' for the CLIP prior)")
        if ckpt != "prior" and not os.path.exists(ckpt):
            raise FileNotFoundError(ckpt)
        self.model = FS.load_model(None if ckpt == "prior" else ckpt, "").eval()
        self.ckpt = ckpt
        self.mode = os.getenv("TTA_FSEL_MODE", "topk")
        self.seed = int(os.getenv("TTA_FSEL_SEED", "22"))
        self.log = os.getenv("TTA_FSEL_LOG", "")
        self.memo = {}
        print(f"[fsel] selector={ckpt} mode={self.mode} k={FU._n()} cache={self.cache_dir}", flush=True)

    def _clip(self):
        if self.clip is None:
            from transformers import CLIPModel, CLIPProcessor

            self.clip = CLIPModel.from_pretrained(CLIP_MODEL).to(self.dev).eval()
            self.proc = CLIPProcessor.from_pretrained(CLIP_MODEL)
        return self.clip, self.proc

    @staticmethod
    def _feat(out):
        f = out if torch.is_tensor(out) else getattr(out, "pooler_output", out[0])
        f = f.float()
        return (f / f.norm(dim=-1, keepdim=True).clamp_min(1e-8)).half().cpu()

    @torch.no_grad()
    def frame_emb(self, frame_dir, paths):
        key = hashlib.md5(str(frame_dir).encode()).hexdigest()[:16]
        f = self.cache_dir / f"{Path(frame_dir).name}_{key}.pt"
        if f.exists():
            d = torch.load(f, map_location="cpu")
            if d["paths"] == paths:
                return d["emb"]
        model, proc = self._clip()
        px = proc(images=[Image.open(p).convert("RGB") for p in paths], return_tensors="pt")["pixel_values"]
        emb = self._feat(model.get_image_features(pixel_values=px.to(self.dev)))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".tmp{os.getpid()}")
        torch.save({"paths": paths, "emb": emb, "clip_model": CLIP_MODEL}, tmp)
        os.replace(tmp, f)
        return emb

    @torch.no_grad()
    def text_emb(self, text):
        model, proc = self._clip()
        t = proc(text=[text], return_tensors="pt", padding=True, truncation=True, max_length=77).to(self.dev)
        return self._feat(model.get_text_features(**t))[0]

    @torch.no_grad()
    def select(self, frame_dir, question, key):
        if key in self.memo:
            return self.memo[key]
        d = Path(frame_dir)
        paths = [str(d / x) for x in sorted(os.listdir(d)) if x.lower().endswith((".jpg", ".jpeg", ".png"))]
        F = self.frame_emb(frame_dir, paths).float()[None]
        q = self.text_emb(question).float()[None]
        N, k = len(paths), min(FU._n(), len(paths))
        s = self.model(F, q, torch.linspace(0, 1, N)[None], torch.ones(1, N, dtype=torch.bool))
        p = torch.softmax(s, -1)[0].double().numpy()
        if self.mode == "topk":
            idx = np.argsort(-p, kind="stable")[:k]
        elif self.mode in ("sample", "random"):
            # sample: from p_theta as in training; random: uniform baseline (same seeding)
            ps = 0.95 * p + 0.05 / N if self.mode == "sample" else np.full(N, 1.0 / N)
            seed = int(hashlib.md5(f"{self.seed}|{key}".encode()).hexdigest()[:8], 16)
            idx = np.random.default_rng(seed).choice(N, size=k, replace=False, p=ps / ps.sum())
        else:
            raise ValueError(f"TTA_FSEL_MODE must be topk, sample or random, got {self.mode}")
        idx = sorted(int(i) for i in idx)
        if self.log:
            with open(self.log, "a") as fh:
                fh.write(json.dumps({"key": key, "frame_dir": str(frame_dir), "question": question, "frames": idx,
                                     "p": [round(float(x), 5) for x in p]}) + "\n")
        sel = [paths[i] for i in idx]
        self.memo[key] = sel
        return sel


_SEL = None


def _selector():
    global _SEL
    if _SEL is None:
        _SEL = _Selector()
    return _SEL


def _visual(dataset, frame_dir, doc, key):
    paths = _selector().select(frame_dir, QUESTION[dataset](doc), key)
    return [Image.open(p).convert("RGB") for p in paths]


# ---- doc_to_visual (doc_to_text / process_results are the *_frames ones: same Frame-k labels, N = TTA_NFRAMES)
def videomme_doc_to_visual_fsel(doc):
    return _visual("videomme", FU.dir_videomme(doc), doc, doc["question_id"])


def longvideobench_doc_to_visual_fsel(doc):
    return _visual("longvideobench", FU.dir_longvideobench(doc), doc, doc["id"])


def videommmu_doc_to_visual_fsel(doc):  # perception / comprehension
    return _visual("videommmu", FU.dir_videommmu(doc), doc, doc["id"])
