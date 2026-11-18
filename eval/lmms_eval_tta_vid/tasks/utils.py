"""Out-of-tree helpers for tta_vid tasks whose prompt comes from run.sh.

The prompt template is read from the TTA_PROMPT env var (run.sh exports its PROMPT variable
there). Placeholders, filled per question from that question's own options:
  {question}  the question text (dataset's own preprocessing kept, e.g. SciVideoBench time->frame)
  {options}   "A. text" lines, one per option
  {letters}   the option letters, e.g. "ABCD" for 4 options, "ABCDE" for 5
A template without {question} is an instruction and is appended: question, options, instruction.

Only the prompt changes. Videos, generation_kwargs, answer parsing and aggregation are the in-tree
ones (re-exported below so each YAML's ``!function utils.<name>`` resolves in this directory).
Open-ended VideoMMMU questions (adaptation) keep the in-tree lmms-eval prompt: a letter-only
prompt does not apply to them.

Answer extraction (*_process_results_tta): for prompts that ask for reasoning ending in 'Answer: X'
(the TTRVid training prompt), the letter after the LAST "Answer:" is passed to the in-tree scorer, so
letters mentioned in the reasoning are not picked up. Responses without "Answer: <letter>" (e.g.
letter-only answers) are passed through unchanged. MCQ only; open-ended VideoMMMU is untouched.
"""

import os
import re

from lmms_eval.tasks.longvideobench.utils import (  # noqa: F401
    longvideobench_aggregate_results,
    longvideobench_doc_to_visual_v,
    longvideobench_process_results,
)
from lmms_eval.tasks.mmvu.utils import (  # noqa: F401
    mmvu_aggregate_results_val,
    mmvu_doc_to_visual_val,
    mmvu_process_results,
)
from lmms_eval.tasks.scivideobench.utils import (  # noqa: F401
    convert_time_to_frames_in_question,
    scivideobench_aggregate_results,
    scivideobench_doc_to_visual,
    scivideobench_process_results,
)
from lmms_eval.tasks.videomme.utils import (  # noqa: F401
    videomme_aggregate_results,
    videomme_doc_to_visual,
    videomme_process_results,
)
from lmms_eval.tasks.videommmu.utils import (  # noqa: F401
    videommmu_aggregate_results,
    videommmu_doc_to_answer,
    videommmu_doc_to_text_adaptation,
    videommmu_doc_to_visual,
    videommmu_process_results,
)

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_PREFIX = re.compile(r"^\s*\(?([A-Z])[\.\)]\s*")


def _template():
    t = os.getenv("TTA_PROMPT", "")
    if not t or t == "default":
        raise RuntimeError("TTA_PROMPT is empty/default; set PROMPT to a prompt text in tta_vid/run.sh")
    if "{question}" not in t:
        t = "{question}\n{options}\n" + t
    return t


def _options(opts):
    """(options block, letters) from a dict {"A": text} or a list of texts, with or without "A." prefixes."""
    if isinstance(opts, dict):
        pairs = [(k, opts[k]) for k in sorted(opts) if opts[k] is not None]
    else:
        opts = [o for o in opts if o is not None and str(o) != "N/A"]
        prefixed = all(_PREFIX.match(str(o)) and _PREFIX.match(str(o)).group(1) == LETTERS[i] for i, o in enumerate(opts))
        pairs = [(LETTERS[i], _PREFIX.sub("", str(o), count=1) if prefixed else str(o)) for i, o in enumerate(opts)]
    return "\n".join(f"{k}. {v}" for k, v in pairs), "".join(k for k, _ in pairs)


_ANSWER = re.compile(r"answer\s*(?:is)?\s*[:：]\s*\**\s*\(?([A-Z])\b", re.IGNORECASE)


def extract_letter(text):
    """Letter after the last 'Answer:' (case-insensitive, allows **A**, (A), A.), else the text unchanged."""
    hits = _ANSWER.findall(text or "")
    return hits[-1].upper() if hits else text


def _with_letter(fn, doc, results):
    return fn(doc, [extract_letter(results[0])] + list(results[1:]))


def render(question, opts):
    options, letters = _options(opts)
    return _template().replace("{question}", question).replace("{options}", options).replace("{letters}", letters)


# ---- MMVU val (MCQ only) ----------------------------------------------------------------------
def mmvu_mc_only(dataset):
    """The 625 multiple-choice items of MMVU val."""
    return dataset.filter(lambda d: d["question_type"] == "multiple-choice")


def mmvu_doc_to_text_tta(doc, lmms_eval_specific_kwargs=None):
    return render(doc["question"], doc["choices"])


# ---- VideoMMMU (perception / comprehension / adaptation) --------------------------------------
def videommmu_doc_to_text_tta(doc, lmms_eval_specific_kwargs=None):
    if doc.get("question_type") != "multiple-choice":
        return videommmu_doc_to_text_adaptation(doc, lmms_eval_specific_kwargs)
    return render(doc["question"], doc["options"])


# ---- VideoMME ---------------------------------------------------------------------------------
def videomme_doc_to_text_tta(doc, lmms_eval_specific_kwargs=None):
    return render(doc["question"], doc["options"])


# ---- LongVideoBench (val, video) --------------------------------------------------------------
def longvideobench_doc_to_text_tta(doc, lmms_eval_specific_kwargs=None):
    return render(doc["question"], [doc.get(f"option{i}") for i in range(5)])


# ---- SciVideoBench ----------------------------------------------------------------------------
def scivideobench_doc_to_text_tta(doc, lmms_eval_specific_kwargs=None):
    duration = doc["video_duration"]
    question = convert_time_to_frames_in_question(doc["question"], duration, int(duration))
    return render(question, doc["options"])


# ---- process_results with 'Answer: X' extraction ------------------------------------------------
def mmvu_process_results_tta(doc, results):
    return _with_letter(mmvu_process_results, doc, results)


def videommmu_process_results_tta(doc, results):
    if doc.get("question_type") != "multiple-choice":
        return videommmu_process_results(doc, results)
    return _with_letter(videommmu_process_results, doc, results)


def videomme_process_results_tta(doc, results):
    return _with_letter(videomme_process_results, doc, results)


def longvideobench_process_results_tta(doc, results):
    return _with_letter(longvideobench_process_results, doc, results)


def scivideobench_process_results_tta(doc, results):
    return _with_letter(scivideobench_process_results, doc, results)
