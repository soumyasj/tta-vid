"""Qualitative examples for TTAVid v3: questions the model gets WRONG with 4 uniformly random frames and RIGHT
with 4 frames sampled from the learned selector p_theta (same checkpoint, prompt and seed).

For each chosen example two figures are written:
  <dataset>/<n>_<key>_frames.png  the question, the 4 random frames (wrong prediction) and the 4 learned frames
                                  (correct prediction)
  <dataset>/<n>_<key>_dist.png    p_theta over all 40 frames: learned picks highlighted, random picks marked,
                                  uniform 1/N reference, with a thumbnail strip of all frames below
plus README.md (all figures with their question, answer and the selection statistics) and flips.json (every flip).

Usage:
  python tta_vid/qualitative.py [--datasets "videomme longvideobench perception"] [--k 4] [--per_dataset 6]
                                [--out /mnt/lustre/.../TTRVid/notes/qualitative]
Examples are ranked by how much more selector mass the learned frames have than the random frames
(sum p over learned picks - sum p over random picks), i.e. the cases where the selector clearly chose different frames.
"""

import argparse
import glob
import json
import math
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results/v3fsel/qwen25vl_7b"

# reference palette (dataviz skill, categorical slots 1-2); text in neutral ink, never in series colour
LEARNED, RANDOM = "#2a78d6", "#eb6834"
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a897f", "#e4e3dc", "#fcfcfb"

METRIC = {"videomme": "videomme_perception_score", "perception": "mmmu_acc", "longvideobench": "lvb_acc"}
NAME = {"videomme": "VideoMME", "perception": "VideoMMMU Perception", "longvideobench": "LongVideoBench"}


def key_of(ds, r):
    return r["question_id"] if ds == "videomme" else r["id"]


def correct(ds, r):
    pred = r["pred_answer"] if ds == "videomme" else r["parsed_pred"]
    return pred == r["answer"], pred


def load_run(ds, mode, k):
    d = RES / f"{ds}_fsel-{mode}-k{k}-v3ep4_prompt_3539d52e"
    recs = {}
    for line in open(glob.glob(f"{d}/*/*samples*.jsonl")[0]):
        s = json.loads(line)
        r = s[METRIC[ds]]
        ok, pred = correct(ds, r)
        recs[key_of(ds, r)] = dict(ok=ok, pred=pred, answer=r["answer"], input=s["input"], raw=s["filtered_resps"])
    sel = {}
    for line in open(d / "fsel_selection.jsonl"):
        x = json.loads(line)
        sel[x["key"]] = x
    return recs, sel


def parse_prompt(text):
    q = re.search(r"Question:\s*(.*?)\nChoices:\n", text, re.S)
    o = re.search(r"Choices:\n(.*?)\n(?:Do not provide|$)", text, re.S)
    return (q.group(1).strip() if q else text), ([l for l in o.group(1).split("\n") if l.strip()] if o else [])


def _paths(frame_dir):
    d = Path(frame_dir)
    return sorted(str(p) for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


DPI = 150


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=12)
    ax.set_facecolor(SURFACE)


def _aspect(path):
    w, h = Image.open(path).size
    return h / w


class _Inch:
    """Lay out axes in inches from the top-left corner of a fixed-size figure."""

    def __init__(self, fig, W, H):
        self.fig, self.W, self.H = fig, W, H

    def axes(self, x, y, w, h):  # y = distance of the TOP edge from the figure top
        return self.fig.add_axes([x / self.W, 1 - (y + h) / self.H, w / self.W, h / self.H])

    def text(self, x, y, t, **kw):
        self.fig.text(x / self.W, 1 - y / self.H, t, va="top", **kw)


def fig_frames(ex, out):
    paths = _paths(ex["frame_dir"])
    k = len(ex["learned"])
    W, M, gap = 22.0, 0.45, 0.25                      # inches
    fw = (W - 2 * M - (k - 1) * gap) / k              # frame width
    fh = fw * _aspect(paths[0])
    q = textwrap.wrap(ex["question"], 120)
    opts = [textwrap.shorten(o, 150) for o in ex["options"][:10]] + [f"Ground truth: {ex['answer']}"]
    head = 0.45 + 0.36 * len(q) + 0.15 + 0.30 * len(opts) + 0.35
    rowh = 0.55 + fh + 0.45
    H = head + 2 * rowh + 0.2
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    L = _Inch(fig, W, H)
    L.text(M, 0.15, f"{NAME[ex['ds']]} · {ex['key']}", fontsize=12, color=MUTED)
    L.text(M, 0.45, "\n".join(q), fontsize=18, color=INK, weight="bold", linespacing=1.25)
    L.text(M, 0.45 + 0.36 * len(q) + 0.15, "\n".join(opts), fontsize=14, color=INK2, family="monospace", linespacing=1.35)
    for row, (name, idx, color, pred, ok) in enumerate([
            ("Random (uniform)", ex["random"], RANDOM, ex["pred_random"], False),
            ("Sampled from learned p_θ", ex["learned"], LEARNED, ex["pred_learned"], True)]):
        y = head + row * rowh
        mass = sum(ex["p"][i] for i in idx)
        L.text(M, y, f"{name}  →  predicts {pred}  {'✓ correct' if ok else '✗ wrong'}"
                     f"        (p_θ mass of these frames: {mass:.2f})", fontsize=16, color=INK, weight="bold")
        for j, i in enumerate(idx):
            ax = L.axes(M + j * (fw + gap), y + 0.55, fw, fh)
            ax.imshow(Image.open(paths[i]).convert("RGB"))
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(color); sp.set_linewidth(5)
            ax.set_xlabel(f"frame {i + 1}/{len(paths)}    p = {ex['p'][i]:.3f}", fontsize=13, color=INK2, labelpad=6)
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


def fig_dist(ex, out):
    p = np.array(ex["p"]); N = len(p); paths = _paths(ex["frame_dir"])
    Ls, Rs = set(ex["learned"]), set(ex["random"])
    W, M = 22.0, 0.45
    cols = min(8, N)
    rows = math.ceil(N / cols)
    tgap = 0.18
    tw = (W - 2 * M - (cols - 1) * tgap) / cols
    th = tw * _aspect(paths[0])
    q = textwrap.wrap(f"{NAME[ex['ds']]} · {ex['question']}", 125)
    head = 0.3 + 0.36 * len(q) + 0.75
    ch = 5.0                                           # chart height
    trow = 0.4 + th + 0.15
    H = head + ch + 1.3 + 0.5 + rows * trow
    fig = plt.figure(figsize=(W, H), facecolor=SURFACE)
    L = _Inch(fig, W, H)
    L.text(M, 0.3, "\n".join(q), fontsize=18, color=INK, weight="bold", linespacing=1.25)
    ent = -(p * np.log(p + 1e-12)).sum()
    L.text(M, 0.3 + 0.36 * len(q) + 0.2,
           f"Learned picks (blue bars, L): predicts {ex['pred_learned']} ✓      Random picks (▲, orange frames): "
           f"predicts {ex['pred_random']} ✗      Ground truth {ex['answer']}      top-4 mass {np.sort(p)[-4:].sum():.2f}"
           f"  ·  effective #frames {math.exp(ent):.1f} / {N}", fontsize=14, color=INK2)
    ax = L.axes(M + 0.75, head, W - 2 * M - 0.75, ch)
    _style(ax)
    x = np.arange(1, N + 1)
    ax.bar(x, p, width=0.72, color=[LEARNED if i in Ls else "#c9c8bf" for i in range(N)], zorder=2)
    ax.axhline(1 / N, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=1)
    ax.text(N + 0.5, 1 / N, f"uniform 1/{N} ", fontsize=12, color=MUTED, va="bottom", ha="right")
    ymax = p.max() * 1.18
    for i in range(N):
        if i in Ls:
            ax.text(i + 1, p[i] + ymax * 0.012, "L", ha="center", va="bottom", fontsize=13, color=INK, weight="bold")
        if i in Rs:
            ax.plot(i + 1, -ymax * 0.035, marker="^", ms=12, color=RANDOM, clip_on=False, zorder=3,
                    markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_ylim(0, ymax); ax.set_xlim(0.3, N + 0.7)
    ax.set_xticks([1] + list(range(5, N + 1, 5)))
    ax.tick_params(axis="x", pad=24)  # room for the random-pick markers between the axis and the tick labels
    ax.set_xlabel("frame (uniformly spaced over the video)", fontsize=13, color=INK2, labelpad=6)
    ax.set_ylabel("p_θ(frame | question)", fontsize=13, color=INK2)
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    # all N frames, 8 per row; picked frames framed in their series colour and tagged in text
    y0 = head + ch + 1.3
    L.text(M, y0, "All frames (blue = learned pick, orange = random pick)", fontsize=14, color=INK, weight="bold")
    for i in range(N):
        r, c = divmod(i, cols)
        tax = L.axes(M + c * (tw + tgap), y0 + 0.5 + r * trow + 0.4, tw, th)
        tax.imshow(Image.open(paths[i]).convert("RGB"))
        tax.set_xticks([]); tax.set_yticks([])
        color = LEARNED if i in Ls else (RANDOM if i in Rs else None)
        for sp in tax.spines.values():
            sp.set_color(color or GRID); sp.set_linewidth(5 if color else 0.8)
        tag = " · learned" if i in Ls else (" · random" if i in Rs else "")
        tax.set_title(f"{i + 1}   p={p[i]:.3f}{tag}", fontsize=12, color=INK if color else MUTED, pad=4,
                      weight="bold" if color else "normal")
    fig.savefig(out, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="videomme longvideobench perception")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--per_dataset", type=int, default=6)
    ap.add_argument("--out", default="/mnt/lustre/work/kuehne/kqr828/WorkSpace/EduVideo/TTRVid/notes/qualitative")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    md = ["# Qualitative: random frames wrong, learned-selector frames right", "",
          f"Qwen2.5-VL-7B, TTAVid v3 checkpoint trained with the learned selector, k={a.k} frames out of TTRVid's 40, "
          "eval prompt, seed 22. Each example: the same question answered wrong with 4 uniformly random frames and right "
          "with 4 frames sampled from the learned distribution p_θ. Ranked by (p_θ mass of learned frames − p_θ mass of "
          "random frames). Generated by `MMEvals/lmms-eval/tta_vid/qualitative.py`.", "",
          "Per example: `*_frames.png` (question + both frame sets) and `*_dist.png` (p_θ over all frames; blue = learned "
          "picks, ▲ = random picks).", ""]
    allflips = {}
    for ds in a.datasets.split():
        rr, rs = load_run(ds, "random", a.k)
        lr, ls = load_run(ds, "sample", a.k)
        flips = []
        for key in rr:
            if key in lr and not rr[key]["ok"] and lr[key]["ok"] and key in ls and key in rs:
                p = ls[key]["p"]
                q, opts = parse_prompt(lr[key]["input"])
                flips.append(dict(ds=ds, key=key, question=q, options=opts, answer=lr[key]["answer"],
                                  pred_random=rr[key]["pred"], pred_learned=lr[key]["pred"],
                                  random=rs[key]["frames"], learned=ls[key]["frames"], p=p, frame_dir=ls[key]["frame_dir"],
                                  margin=sum(p[i] for i in ls[key]["frames"]) - sum(p[i] for i in rs[key]["frames"])))
        n_rev = sum(1 for key in rr if key in lr and rr[key]["ok"] and not lr[key]["ok"])
        flips.sort(key=lambda e: -e["margin"])
        allflips[ds] = [{k: v for k, v in e.items() if k != "p"} for e in flips]
        md += [f"## {NAME[ds]}", "",
               f"{len(flips)} questions flip wrong→right with learned frames ({n_rev} flip right→wrong). "
               f"Top {min(a.per_dataset, len(flips))} shown.", ""]
        (out / ds).mkdir(exist_ok=True)
        for n, ex in enumerate(flips[:a.per_dataset], 1):
            stem = f"{n:02d}_{re.sub(r'[^A-Za-z0-9_-]', '_', str(ex['key']))}"
            fig_frames(ex, out / ds / f"{stem}_frames.png")
            fig_dist(ex, out / ds / f"{stem}_dist.png")
            md += [f"### {n}. {ex['question']}", "",
                   f"GT **{ex['answer']}** · random frames {[i + 1 for i in ex['random']]} → {ex['pred_random']} ✗ · "
                   f"learned frames {[i + 1 for i in ex['learned']]} → {ex['pred_learned']} ✓ · "
                   f"p_θ mass learned {sum(ex['p'][i] for i in ex['learned']):.2f} vs random "
                   f"{sum(ex['p'][i] for i in ex['random']):.2f}", "",
                   f"![frames]({ds}/{stem}_frames.png)", "", f"![distribution]({ds}/{stem}_dist.png)", ""]
            print(f"  {ds} {n}: {ex['key']}  margin {ex['margin']:.2f}", flush=True)
    (out / "README.md").write_text("\n".join(md) + "\n")
    (out / "flips.json").write_text(json.dumps(allflips, indent=1))
    print(f"wrote {out}/README.md, flips.json and figures")


if __name__ == "__main__":
    main()
