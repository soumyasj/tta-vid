"""
Frame-sampling simulation with multiplicative-weights and optional Gaussian neighbor spillover.

- N total frames (default 40)
- Sample k frames per epoch without replacement (default 8), split into two equal batches of 4
- Batch-1 gets reward r1(t) in [0,1], Batch-2 gets reward r2(t) in [0,1]
- Weights updated in log-space:
    log_w += alpha * delta * I_batch + (1-alpha) * delta * (I_batch convolved with Gaussian(sigma))
  where delta = eta * clip(reward - baseline, ±clip_adv)
- Sampling distribution each epoch uses exploration floor:
    p = (1 - eps) * (w / sum(w)) + eps / N

Outputs:
- Plots: rewards, heatmap over frames×epochs, and time-series for selected frames
- Optional CSV of probabilities over epochs

Requires: numpy, matplotlib
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ---------------------- helpers ----------------------

def gaussian_kernel1d(sigma: float, radius: int | None = None) -> np.ndarray:
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    if radius is None:
        radius = int(math.ceil(3 * sigma))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return k

def reflect_conv1d_same(signal: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    r = (len(kernel) - 1) // 2
    pad = np.pad(signal, (r, r), mode="reflect")
    return np.convolve(pad, kernel, mode="valid")

def to_prob_from_weights(w: np.ndarray, eps: float) -> np.ndarray:
    N = w.size
    q = w / w.sum()
    return (1 - eps) * q + eps / N

def parse_frames_list(s: str) -> list[int]:
    out = []
    for tok in s.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a, b = tok.split("-")
            out.extend(list(range(int(a), int(b) + 1)))
        else:
            out.append(int(tok))
    return out


# ---------------------- reward schedules ----------------------

def schedule_linear(t: int, T: int, r1_start: float, r1_end: float, r2_start: float, r2_end: float) -> tuple[float, float]:
    x = t / max(1, T - 1)
    r1 = (1 - x) * r1_start + x * r1_end
    r2 = (1 - x) * r2_start + x * r2_end
    return float(r1), float(r2)

def schedule_step(t: int, T: int, r1_low: float, r1_high: float, switch_epoch: int) -> tuple[float, float]:
    r1 = r1_low if t < switch_epoch else r1_high
    r2 = 1.0 - r1
    return float(r1), float(r2)

def schedule_file(t: int, rows: list[tuple[float, float]]) -> tuple[float, float]:
    # rows must be length T, each (r1, r2). clamp t
    t = max(0, min(t, len(rows) - 1))
    r1, r2 = rows[t]
    return float(r1), float(r2)


# ---------------------- simulation core ----------------------

def simulate(
    N: int,
    k: int,
    epochs: int,
    seed: int,
    eta: float,
    clip_adv: float,
    eps: float,
    decay: float,
    neighbor_sigma: float | None,
    neighbor_alpha: float,
    baseline: float | None,       # None means use mean(r1, r2)
    reward_mode: str,
    reward_args: dict,
):
    rng = np.random.default_rng(seed)

    # weights in log-space, start uniform
    w = np.ones(N, dtype=np.float64)
    log_w = np.log(w)

    # neighbor kernel
    use_gauss = neighbor_sigma is not None and neighbor_sigma > 0
    if use_gauss:
        kernel = gaussian_kernel1d(neighbor_sigma)

    # storage
    p_hist = np.zeros((epochs, N), dtype=np.float64)
    r1_hist = np.zeros(epochs, dtype=np.float64)
    r2_hist = np.zeros(epochs, dtype=np.float64)
    sampled = []

    for t in range(epochs):
        # decay toward 1
        if decay and decay > 0:
            w = (1 - decay) * np.exp(log_w) + decay
            log_w = np.log(w)

        # sampling probabilities with exploration
        p = to_prob_from_weights(np.exp(log_w), eps)
        p_hist[t] = p

        # sample without replacement
        idx = rng.choice(N, size=k, replace=False, p=p)
        sampled.append(idx)

        # split into two batches
        b1 = idx[:k // 2]
        b2 = idx[k // 2:]

        # rewards
        if reward_mode == "linear":
            r1, r2 = schedule_linear(t, epochs, **reward_args)
        elif reward_mode == "step":
            r1, r2 = schedule_step(t, epochs, **reward_args)
        elif reward_mode == "file":
            r1, r2 = schedule_file(t, reward_args["rows"])
        else:
            raise ValueError("Unknown reward_mode")
        r1_hist[t] = r1
        r2_hist[t] = r2

        base = (r1 + r2) / 2.0 if baseline is None else float(baseline)

        # impulses
        imp1 = np.zeros(N, dtype=np.float64); imp1[b1] = 1.0
        imp2 = np.zeros(N, dtype=np.float64); imp2[b2] = 1.0

        # batch 1 update
        adv1 = np.clip(r1 - base, -clip_adv, +clip_adv)
        if adv1 != 0.0:
            d1 = eta * adv1
            log_w += neighbor_alpha * d1 * imp1
            if use_gauss and neighbor_alpha < 1.0:
                conv1 = reflect_conv1d_same(imp1, kernel)
                log_w += (1.0 - neighbor_alpha) * d1 * conv1

        # batch 2 update
        adv2 = np.clip(r2 - base, -clip_adv, +clip_adv)
        if adv2 != 0.0:
            d2 = eta * adv2
            log_w += neighbor_alpha * d2 * imp2
            if use_gauss and neighbor_alpha < 1.0:
                conv2 = reflect_conv1d_same(imp2, kernel)
                log_w += (1.0 - neighbor_alpha) * d2 * conv2

        # normalize weights: mean weight = 1
        w = np.exp(log_w)
        w *= (N / w.sum())
        log_w = np.log(w)

    return p_hist, r1_hist, r2_hist, sampled


# ---------------------- plotting ----------------------

def plot_results(p_hist: np.ndarray, r1_hist: np.ndarray, r2_hist: np.ndarray, frames_to_plot: list[int], save_prefix: Path | None):
    T, N = p_hist.shape

    # rewards
    plt.figure(figsize=(8, 4))
    plt.plot(np.arange(T), r1_hist, label="r1 (first half of sample)")
    plt.plot(np.arange(T), r2_hist, label="r2 (second half of sample)")
    plt.xlabel("Epoch"); plt.ylabel("Reward"); plt.title("Batch rewards")
    plt.legend(); plt.tight_layout()
    if save_prefix: plt.savefig(f"{save_prefix}_rewards.png", dpi=160)
    plt.show()

    # heatmap
    plt.figure(figsize=(10, 6))
    plt.imshow(p_hist.T, aspect='auto', origin='lower')
    plt.colorbar(label="Sampling probability")
    plt.xlabel("Epoch"); plt.ylabel("Frame index"); plt.title("Per-frame sampling probability")
    plt.tight_layout()
    if save_prefix: plt.savefig(f"{save_prefix}_heatmap.png", dpi=160)
    plt.show()

    # per-frame curves
    frames = [f for f in frames_to_plot if 0 <= f < N]
    if frames:
        plt.figure(figsize=(9, 5))
        for f in frames:
            plt.plot(np.arange(T), p_hist[:, f], label=f"frame {f}")
        plt.xlabel("Epoch"); plt.ylabel("Probability"); plt.title("Selected frames")
        plt.legend(); plt.tight_layout()
        if save_prefix: plt.savefig(f"{save_prefix}_frames.png", dpi=160)
        plt.show()


# ---------------------- CSV export ----------------------

def save_csv(p_hist: np.ndarray, path: Path):
    T, N = p_hist.shape
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        header = ["epoch"] + [f"frame_{i}" for i in range(N)]
        writer.writerow(header)
        for t in range(T):
            writer.writerow([t] + list(p_hist[t]))


# ---------------------- CLI ----------------------

def main():
    ap = argparse.ArgumentParser(description="Simulate frame sampling with multiplicative-weights and neighbor spillover.")
    # problem size
    ap.add_argument("--N", type=int, default=40, help="Total frames")
    ap.add_argument("--k", type=int, default=8, help="Frames sampled per epoch (without replacement)")
    ap.add_argument("--epochs", type=int, default=60, help="Number of epochs")
    ap.add_argument("--seed", type=int, default=123, help="RNG seed")

    # update hyperparams
    ap.add_argument("--eta", type=float, default=2.0, help="Learning rate")
    ap.add_argument("--clip-adv", type=float, default=0.4, help="Clip on (reward - baseline)")
    ap.add_argument("--eps", type=float, default=0.05, help="Exploration floor")
    ap.add_argument("--decay", type=float, default=0.01, help="Weight decay toward 1 each epoch")
    ap.add_argument("--neighbor-sigma", type=float, default=2.0, help="Gaussian sigma in frames; 0 disables")
    ap.add_argument("--neighbor-alpha", type=float, default=0.5, help="Center vs neighbor mix. 1.0 center only")

    # baseline
    ap.add_argument("--baseline", type=str, default="mean", help="'mean' or a float value (e.g., 0.5)")

    # rewards
    ap.add_argument("--reward-mode", choices=["linear", "step", "file"], default="linear")
    ap.add_argument("--r1-start", type=float, default=0.0, help="Linear: r1 at epoch 0")
    ap.add_argument("--r1-end", type=float, default=1.0, help="Linear: r1 at last epoch")
    ap.add_argument("--r2-start", type=float, default=1.0, help="Linear: r2 at epoch 0")
    ap.add_argument("--r2-end", type=float, default=0.0, help="Linear: r2 at last epoch")
    ap.add_argument("--step-switch", type=int, default=30, help="Step schedule switch epoch")
    ap.add_argument("--r1-low", type=float, default=0.2, help="Step: r1 before switch")
    ap.add_argument("--r1-high", type=float, default=0.8, help="Step: r1 after switch")
    ap.add_argument("--rewards-csv", type=str, default="", help="CSV with columns r1,r2 per epoch for reward-mode=file")

    # outputs
    ap.add_argument("--frames", type=str, default="0,5,10,15,20,30", help="Frames to plot, e.g. '0,5,10-15'")
    ap.add_argument("--save-prefix", type=str, default="", help="Prefix to save PNGs and CSV; empty means only show")
    ap.add_argument("--save-csv", action="store_true", help="Also save probabilities to CSV")

    args = ap.parse_args()

    if args.k % 2 != 0:
        print("k must be even because batches are split in half.", file=sys.stderr)
        sys.exit(1)

    # reward config
    reward_args = {}
    if args.reward_mode == "linear":
        reward_args = dict(r1_start=args.r1_start, r1_end=args.r1_end,
                           r2_start=args.r2_start, r2_end=args.r2_end)
    elif args.reward_mode == "step":
        reward_args = dict(r1_low=args.r1_low, r1_high=args.r1_high,
                           switch_epoch=args.step_switch)
    elif args.reward_mode == "file":
        path = Path(args.rewards_csv)
        if not path.exists():
            print("Provide --rewards-csv with columns r1,r2.", file=sys.stderr)
            sys.exit(1)
        rows = []
        with path.open() as f:
            for line in f:
                line = line.strip()
                if not line or line.lower().startswith("r1"):
                    # allow header
                    if "," in line and line.lower().startswith("r1"):
                        continue
                    if not line:
                        continue
                parts = line.split(",")
                if len(parts) < 2:
                    continue
                rows.append((float(parts[0]), float(parts[1])))
        reward_args = dict(rows=rows)

    # neighbor sigma handling
    neighbor_sigma = None if args.neighbor_sigma <= 0 else float(args.neighbor_sigma)

    # baseline parsing
    if args.baseline == "mean":
        baseline = None
    else:
        baseline = float(args.baseline)

    # run simulation
    p_hist, r1_hist, r2_hist, sampled = simulate(
        N=args.N,
        k=args.k,
        epochs=args.epochs,
        seed=args.seed,
        eta=args.eta,
        clip_adv=args.clip_adv,
        eps=args.eps,
        decay=args.decay,
        neighbor_sigma=neighbor_sigma,
        neighbor_alpha=args.neighbor_alpha,
        baseline=baseline,
        reward_mode=args.reward_mode,
        reward_args=reward_args,
    )

    # plots
    frames_to_plot = parse_frames_list(args.frames)
    save_prefix = Path(args.save_prefix) if args.save_prefix else None
    plot_results(p_hist, r1_hist, r2_hist, frames_to_plot, save_prefix)

    # CSV
    if args.save_csv and save_prefix:
        save_csv(p_hist, Path(f"{save_prefix}_probs.csv"))
        print(f"Saved CSV: {save_prefix}_probs.csv")

if __name__ == "__main__":
    main()