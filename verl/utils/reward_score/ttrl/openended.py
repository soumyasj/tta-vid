"""Open-ended answers for the TTRL reward (task "openended", data_source "OPENQA-TTT", e.g. VideoSimpleQA).

The MCQ verifier (task "gpqa") reads a choice letter, so free text collapses to its first letter
("Answer: Electrolytic reduction" -> "E"). Here the answer is the text after the LAST "Answer:", and two answers
count as the same by fuzzy text match:
  - normalise with VQANormalizer (lowercase, punctuation, articles, number words) and split into a word set;
  - numbers and ordinals must be identical ("first law" != "second law", "3 cells" != "4 cells");
  - |shared words| / |words of the shorter answer| >= SIMILARITY.

No ground truth is used for the vote. Correctness against the ground truth is judged separately by the LLM judge
(pass@k subset selection, final eval); the fuzzy comparison with the ground truth is only a logged training metric.
"""
import re

from verl.utils.reward_score.ttrl.vqa_normalizer import VQANormalizer

SIMILARITY = 0.6
MAX_ANSWER_WORDS = 12  # the training prompt asks for "a single short phrase"

_NORMALIZER = VQANormalizer()
_SPECIAL_TOKEN = re.compile(r"<\|.*?\|>")
_ANSWER_MARKER = re.compile(r"answer\s*[:：]", re.IGNORECASE)
_WORD = re.compile(r"\w+")
_ORDINALS = {"first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
             "1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th", "9th", "10th"}


def normalize_answer(text):
    return " ".join(_WORD.findall(_NORMALIZER.normalize(str(text or "").replace("*", " "))))


def extract_open_answer(text):
    """Normalised short answer of a response, "" if there is none. Idempotent: the reward code extracts answers
    that have already been extracted (and passes them as labels)."""
    text = _SPECIAL_TOKEN.sub("", str(text or ""))
    marks = list(_ANSWER_MARKER.finditer(text))
    if marks:
        lines = [l for l in text[marks[-1].end():].split("\n") if l.strip()]
        words = (lines[0] if lines else "").split()
    else:  # no "Answer:": only a bare short phrase counts, not unfinished reasoning
        lines = [l for l in text.split("\n") if l.strip()]
        words = lines[-1].split() if lines else []
        if len(words) > MAX_ANSWER_WORDS:
            return ""
    return normalize_answer(" ".join(words[:MAX_ANSWER_WORDS]))


def same_answer(a, b):
    a, b = normalize_answer(a), normalize_answer(b)
    if not a or not b:
        return False
    if a == b:
        return True
    A, B = set(a.split()), set(b.split())
    numbers = lambda s: {w for w in s if w in _ORDINALS or any(c.isdigit() for c in w)}  # noqa: E731
    if numbers(A) != numbers(B):
        return False
    return len(A & B) / min(len(A), len(B)) >= SIMILARITY


def fuzzy_reward(answer, label):
    return 1.0 if same_answer(extract_open_answer(answer), label) else 0.0


def canonicalize_answers(answers):
    """Replace each answer by its group's representative, so the usual Counter vote works on groups.
    Deterministic: the most frequent forms found the groups (ties: first seen). Empty answers stay ""."""
    counts = {}
    for a in answers:
        if a:
            counts[a] = counts.get(a, 0) + 1
    reps, mapping = [], {"": ""}
    for a in sorted(counts, key=lambda x: -counts[x]):  # stable: ties keep first-seen order
        rep = next((r for r in reps if same_answer(a, r)), None)
        if rep is None:
            reps.append(a)
            rep = a
        mapping[a] = rep
    return [mapping[a] for a in answers]
