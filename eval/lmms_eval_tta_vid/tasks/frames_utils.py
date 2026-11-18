"""JPEG-frame input for the tta_vid tasks (tasks *_frames.yaml).

Same questions, prompts and scoring as the .mp4 tasks, but the visual input is TTRVid's own pre-extracted
frames instead of the decoded video:
  frames   : the 40 uniformly spaced JPEGs per video that TTRVid trained on
             (data/EduVideo/<dataset>/uniform40frames, videommmu adaptation: uniform40frames_adap,
             videomme: data_preprocessed_40frames), N of them taken evenly spaced (TTA_NFRAMES, default 32;
             with 32 of 40 the first and last frame are always included).
  input    : separate images, each preceded by its label, as in the TTRVid training parquets:
                 Frame-1:<image>Frame-2:<image>...Frame-N:<image> \n<prompt>
             The image tag depends on the lmms-eval wrapper (TTA_IMG_TAG):
                 internvl -> "<image>"   (internvl3 modality=image keeps tags that match the image count)
                 qwen     -> "<image k>" (qwen2_5_vl interleave_visuals=True puts image k at that tag)
  prompt   : TTA_PROMPT as in utils.py; TTA_PROMPT=default -> the dataset's own lmms-eval prompt and
             its own process_results (exactly as the .mp4 task), otherwise the tta prompt and the
             'Answer: X' extraction of utils.*_process_results_tta.
"""

import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

from lmms_eval.tasks.longvideobench.utils import longvideobench_doc_to_text  # noqa: F401
from lmms_eval.tasks.scivideobench.utils import scivideobench_doc_to_text  # noqa: F401
from lmms_eval.tasks.videomme.utils import videomme_doc_to_text  # noqa: F401
from lmms_eval.tasks.videommmu.utils import (  # noqa: F401
    videommmu_doc_to_text_adaptation,
    videommmu_doc_to_text_perception_comprehension,
)

def _load_module(name, path):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_HERE = Path(__file__).resolve().parent
U = _load_module("tta_vid_tasks_utils", _HERE / "utils.py")  # the .mp4 tta helpers (prompt render, 'Answer: X')
# The mmvu .mp4 run (default prompt) used task mmvu_val_mc_pr_default from eval_scripts/mmvu_prompts; same functions here.
_M = _load_module("mmvu_prompts_utils", _HERE.parents[1] / "eval_scripts/mmvu_prompts/tasks/utils.py")
mmvu_doc_to_text_prompt, mmvu_process_results_prompt = _M.mmvu_doc_to_text_prompt, _M.mmvu_process_results_prompt

# re-exported for the YAMLs
mmvu_mc_only = U.mmvu_mc_only
mmvu_aggregate_results_val = U.mmvu_aggregate_results_val
videommmu_aggregate_results = U.videommmu_aggregate_results
videommmu_doc_to_answer = U.videommmu_doc_to_answer
scivideobench_aggregate_results = U.scivideobench_aggregate_results
videomme_aggregate_results = U.videomme_aggregate_results
longvideobench_aggregate_results = U.longvideobench_aggregate_results

FRAMES = Path(os.getenv("TTA_FRAMES_ROOT", "/mnt/lustre/work/kuehne/kqr828/data/EduVideo"))
_IMG_NUM = re.compile(r"<image (\d+)>")


def _default_prompt():
    return os.getenv("TTA_PROMPT", "") in ("", "default")


def _pick(n_have, n_want):
    if n_have <= n_want:
        return list(range(n_have))
    return sorted({int(round(x)) for x in np.linspace(0, n_have - 1, n_want)})


def frame_paths(frame_dir):
    d = Path(frame_dir)
    files = sorted(f for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))
    if not files:
        raise FileNotFoundError(f"no frames in {d}")
    return [str(d / files[i]) for i in _pick(len(files), int(os.getenv("TTA_NFRAMES", "32")))]


def _load(frame_dir):
    return [Image.open(p).convert("RGB") for p in frame_paths(frame_dir)]


def _with_frames(text, n):
    """Prefix 'Frame-k:<tag>' for each image.

    Question text that itself contains the wrapper's placement tag is defused minimally, so only our
    tags place images: VideoMMMU adaptation questions say '<image 1>' (293 of 300); internvl3 only
    counts the exact '<image>' so that text is kept as in the .mp4 run, qwen2_5_vl places at
    '<image k>' so it becomes '<image1>'.
    """
    tag = os.getenv("TTA_IMG_TAG", "")
    if tag not in ("internvl", "qwen"):
        raise RuntimeError("TTA_IMG_TAG must be internvl or qwen (set by tta_vid/run.sh)")
    text = text.replace("<image>", "image") if tag == "internvl" else _IMG_NUM.sub(r"<image\1>", text)
    prefix = "".join(f"Frame-{k}:" + ("<image>" if tag == "internvl" else f"<image {k}>") for k in range(1, n + 1))
    return f"{prefix} \n{text}"


def _n():
    return int(os.getenv("TTA_NFRAMES", "32"))


# ---- frame directories --------------------------------------------------------------------------
def dir_videommmu(doc):
    return FRAMES / "videommmu/uniform40frames" / doc["id"]


def dir_videommmu_adaptation(doc):
    return FRAMES / "videommmu/uniform40frames_adap" / doc["id"]


def dir_mmvu(doc):
    rel = doc["video_path"].split("videos/")[-1].rsplit(".", 1)[0]
    return FRAMES / "mmvu/uniform40frames" / rel


def dir_scivideobench(doc):
    return FRAMES / "scivideobench/uniform40frames" / f"jove_{doc['video_id']}"


def dir_videomme(doc):
    return FRAMES / "videomme/data_preprocessed_40frames" / doc["videoID"]


def dir_longvideobench(doc):
    vid = str(doc["video_id"])
    if vid.startswith("@"):  # TTRVid's LongVideoBenchAdapter._normalize_video_id
        if "-" in vid:
            vid = vid.split("-", 1)[1]
        if "_" in vid:
            vid = vid.rsplit("_", 1)[0]
    return FRAMES / "longvbench/uniform40frames" / vid


# ---- doc_to_visual ------------------------------------------------------------------------------
def videommmu_doc_to_visual_frames(doc):
    return _load(dir_videommmu(doc))


def videommmu_adaptation_doc_to_visual_frames(doc):
    return _load(dir_videommmu_adaptation(doc))


def mmvu_doc_to_visual_frames(doc):
    return _load(dir_mmvu(doc))


def scivideobench_doc_to_visual_frames(doc):
    return _load(dir_scivideobench(doc))


def videomme_doc_to_visual_frames(doc):
    return _load(dir_videomme(doc))


def longvideobench_doc_to_visual_frames(doc):
    return _load(dir_longvideobench(doc))


# ---- doc_to_text: dataset prompt (TTA_PROMPT=default) or tta prompt, with the Frame-k prefix -----
def _text(default_fn, tta_fn, doc, kw):
    base = default_fn(doc, kw) if _default_prompt() else tta_fn(doc, kw)
    return _with_frames(base, _n())


def videommmu_doc_to_text_frames(doc, lmms_eval_specific_kwargs=None):
    return _text(videommmu_doc_to_text_perception_comprehension, U.videommmu_doc_to_text_tta, doc, lmms_eval_specific_kwargs)


def videommmu_adaptation_doc_to_text_frames(doc, lmms_eval_specific_kwargs=None):
    return _text(videommmu_doc_to_text_adaptation, U.videommmu_doc_to_text_tta, doc, lmms_eval_specific_kwargs)


def mmvu_doc_to_text_frames(doc, lmms_eval_specific_kwargs=None):
    return _text(mmvu_doc_to_text_prompt, U.mmvu_doc_to_text_tta, doc, lmms_eval_specific_kwargs)


def scivideobench_doc_to_text_frames(doc, lmms_eval_specific_kwargs=None):
    return _text(scivideobench_doc_to_text, U.scivideobench_doc_to_text_tta, doc, lmms_eval_specific_kwargs)


def videomme_doc_to_text_frames(doc, lmms_eval_specific_kwargs=None):
    return _text(videomme_doc_to_text, U.videomme_doc_to_text_tta, doc, lmms_eval_specific_kwargs)


def longvideobench_doc_to_text_frames(doc, lmms_eval_specific_kwargs=None):
    return _text(longvideobench_doc_to_text, U.longvideobench_doc_to_text_tta, doc, lmms_eval_specific_kwargs)


# ---- process_results: in-tree for the dataset prompt, 'Answer: X' extraction for tta prompts -----
def _pr(default_fn, tta_fn):
    def fn(doc, results):
        return (default_fn if _default_prompt() else tta_fn)(doc, results)

    return fn


videommmu_process_results_frames = _pr(U.videommmu_process_results, U.videommmu_process_results_tta)
mmvu_process_results_frames = _pr(mmvu_process_results_prompt, U.mmvu_process_results_tta)
scivideobench_process_results_frames = _pr(U.scivideobench_process_results, U.scivideobench_process_results_tta)
videomme_process_results_frames = _pr(U.videomme_process_results, U.videomme_process_results_tta)
longvideobench_process_results_frames = _pr(U.longvideobench_process_results, U.longvideobench_process_results_tta)
