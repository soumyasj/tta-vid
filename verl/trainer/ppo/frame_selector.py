"""
Learnable, universal, per-frame frame selector for TTRVid (TTAVid v3).

A small network scores every frame from frozen CLIP features, shared across all videos and questions:

  x_i = [F_i (512), q (512), F_i*q (512), c_i = F_i.q (1), Fourier(t_i) (2*n_fourier)]   1553-d
  h_i = Dropout(GELU(Linear_{1553->256}(LayerNorm(x_i))))
  g_i = Linear_{256->1}(GELU(Linear_{256->256}(h_i)))           last layer zero-init
  s_i = (g_i + w_clip * c_i) / T                                w_clip init 50 (= 1/0.02), T init 1
  p_theta = softmax_i(s_i)

At init g == 0, so p_theta == softmax(50 * F.q), the CLIP prior. The 4 frames of a copy are drawn
from p_theta without replacement (np.random.choice(p=...), i.e. Plackett-Luce), so the
probability of the unordered set S is exact: logsumexp over the 4! draw orders.

Online update (trainer, driver process, CPU), once per training step, using the TTRL rewards:
  every rollout row j has its own frame set S_j and its majority-vote reward r_j
  A_j  = r_j - mean(r over rows of the same question)
  L    = - mean_j A_j * log P_theta(S_j)  - ent_coef * H(p_theta)
This is REINFORCE with a per-question baseline, the parametric form of the bandit update
(the bandit is the special case where s is a free per-video logit table).

Sampling floor: p = (1 - uniform_mix) * p + uniform_mix / N   (default uniform_mix = 0.05).

Optional combination with the per-video bandit (bandit_weight = lambda):
  log p = log p_theta + lambda * (log bandit_current - log bandit_seed)
lambda = 0: pure learned prior.  lambda = 1: learned prior plus whatever the bandit learned on top
of its CLIP seed for this video.

Files:
  cache  (built once by examples/ttavid_v3/build_selector_cache.py):
         {"videos": {video_id: {"paths": [N], "emb": fp16 [N,512]}},
          "questions": {question_text: fp16 [512]}, "meta": {...}}
  state  (written by the trainer after every update, re-read by the dataloader when it changes):
         {"state_dict", "model_kwargs", "step", "epoch"}

Model / set-logprob code is identical to Video-R2/data_filter/code/frame_selector/model.py, so an
offline checkpoint (train_offline.py best.pt) loads directly via init_ckpt.
"""
import itertools
import math
import os

import numpy as np
import torch
import torch.nn as nn

# ----------------------------------------------------------------------------- model


class FrameScorer(nn.Module):
    def __init__(self, d_clip=512, d=256, n_fourier=8, dropout=0.1, w_clip_init=50.0, frame_only=False):
        super().__init__()
        self.frame_only = frame_only
        in_dim = (d_clip if frame_only else 3 * d_clip + 1) + 2 * n_fourier
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d), nn.GELU(), nn.Dropout(dropout))
        self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.w_clip = nn.Parameter(torch.tensor(0.0 if frame_only else float(w_clip_init)))
        self.log_T = nn.Parameter(torch.zeros(()))
        self.register_buffer("freqs", (2.0 ** torch.arange(n_fourier)) * math.pi, persistent=False)

    def forward(self, F, q, t, mask):
        """F [B,N,512], q [B,512], t [B,N] in [0,1], mask [B,N] bool -> scores [B,N] (-inf on padding)."""
        pe = torch.cat([torch.sin(t[..., None] * self.freqs), torch.cos(t[..., None] * self.freqs)], -1)
        if self.frame_only:
            c = torch.zeros_like(t)
            x = torch.cat([F, pe], -1)
        else:
            qe = q[:, None, :].expand_as(F)
            c = (F * qe).sum(-1)
            x = torch.cat([F, qe, F * qe, c[..., None], pe], -1)
        g = self.head(self.inp(x)).squeeze(-1)
        s = (g + self.w_clip * c) / self.log_T.exp()
        return s.masked_fill(~mask, float("-inf"))


_PERM_CACHE = {}


def set_logprob(scores, S):
    """Exact log P of the UNORDERED set S drawn without replacement (Plackett-Luce).
    scores [B,N] (-inf on invalid), S [B,G,k] long -> [B,G]"""
    B, G, k = S.shape
    key = (k, scores.device)
    if key not in _PERM_CACHE:
        _PERM_CACHE[key] = torch.tensor(list(itertools.permutations(range(k))), device=scores.device)
    perms = _PERM_CACHE[key]
    s_sel = scores.gather(1, S.reshape(B, -1)).view(B, G, k)
    ordered = s_sel[..., perms]                                          # [B,G,P,k]
    lse_all = torch.logsumexp(scores, -1)[:, None, None, None]
    removed = torch.logcumsumexp(ordered, -1)
    removed = torch.cat([torch.full_like(removed[..., :1], float("-inf")), removed[..., :-1]], -1)
    frac = (removed - lse_all).clamp(max=-1e-7)
    denom = lse_all + torch.log1p(-torch.exp(frac))
    return torch.logsumexp((ordered - denom).sum(-1), -1)


# ----------------------------------------------------------------------------- helpers


def question_text(prompt):
    """Question used for the CLIP text embedding. `prompt` is the parquet chat list or a string.
    Must be identical in build_selector_cache.py and in the dataset."""
    if isinstance(prompt, (list, tuple, np.ndarray)):
        prompt = " ".join(m["content"] for m in prompt if m.get("role", "user") == "user")
    for line in str(prompt).split("\n"):
        if line.strip().startswith("Question:"):
            return line.strip()[len("Question:"):].strip()
    return str(prompt).replace("<image>", " ").strip()


def video_id_of(path):
    """Same key as the bandit (.npy) uses: the frame folder name."""
    return path.split("/")[-2]


def default_state_path(frame_dist_path):
    return os.path.splitext(frame_dist_path)[0] + ".selector.pt"


def _cfg_get(cfg, key, default):
    if cfg is None:
        return default
    v = cfg.get(key, default) if hasattr(cfg, "get") else getattr(cfg, key, default)
    return default if v is None else v


class _Cache:
    def __init__(self, cache_path):
        d = torch.load(cache_path, map_location="cpu")
        self.videos = d["videos"]
        self.questions = d["questions"]
        self.pos = {vid: {p: i for i, p in enumerate(v["paths"])} for vid, v in self.videos.items()}

    def inputs(self, video_id, qtext):
        v = self.videos[video_id]
        F = v["emb"].float()[None]                                   # [1,N,512]
        q = self.questions[qtext].float()[None]                      # [1,512]
        N = F.shape[1]
        t = torch.linspace(0, 1, N)[None]
        mask = torch.ones(1, N, dtype=torch.bool)
        return F, q, t, mask


# ----------------------------------------------------------------------------- dataset side (sampling)


class FrameSelectorSampler:
    """Used inside RLHFDataset.__getitem__ (CPU, dataloader workers). Read-only: reloads the
    trainer-written state file whenever its mtime changes."""

    def __init__(self, cfg, frame_dist_path):
        self.cache_path = _cfg_get(cfg, "cache_path", "")
        self.state_path = _cfg_get(cfg, "state_path", "") or default_state_path(frame_dist_path)
        self.bandit_weight = float(_cfg_get(cfg, "bandit_weight", 0.0))
        # p = (1-eps) p + eps/N keeps every frame reachable (np.random.choice(size=4, replace=False)
        # needs >= 4 non-zero entries) and stops p_theta from collapsing onto a few frames
        self.uniform_mix = float(_cfg_get(cfg, "uniform_mix", 0.05))
        self.init_ckpt = _cfg_get(cfg, "init_ckpt", "")
        self.w_clip_init = float(_cfg_get(cfg, "w_clip_init", 50.0))
        self._cache = None
        self._model = None
        self._mtime = None

    def _ensure(self):
        if self._cache is None:
            self._cache = _Cache(self.cache_path)
        src = self.state_path if os.path.exists(self.state_path) else None
        mtime = os.path.getmtime(src) if src else -1.0
        if self._model is None or mtime != self._mtime:
            self._model = load_model(src, self.init_ckpt, self.w_clip_init)
            self._model.eval()
            self._mtime = mtime

    @torch.no_grad()
    def probs(self, video_id, image_paths, prompt, bandit_prob=None, bandit_seed=None):
        """Sampling distribution over the row's frames (aligned with image_paths), or None if the
        video/question is not in the cache (caller then falls back to the bandit)."""
        self._ensure()
        qtext = question_text(prompt)
        if video_id not in self._cache.videos or qtext not in self._cache.questions:
            return None
        if list(self._cache.videos[video_id]["paths"]) != list(image_paths):
            return None
        logp = torch.log_softmax(self._model(*self._cache.inputs(video_id, qtext)), -1)[0].double().numpy()
        if self.bandit_weight > 0 and bandit_prob is not None and bandit_seed is not None:
            eps = 1e-12
            logp = logp + self.bandit_weight * (np.log(np.asarray(bandit_prob, np.float64) + eps)
                                                - np.log(np.asarray(bandit_seed, np.float64) + eps))
        p = np.exp(logp - logp.max())
        p = (1.0 - self.uniform_mix) * p / p.sum() + self.uniform_mix / len(p)
        return p / p.sum()


def load_model(state_path=None, init_ckpt="", w_clip_init=50.0):
    """state file (online) > init_ckpt (offline best.pt) > fresh model (= CLIP prior, softmax(w_clip_init * F.q))."""
    for path in (state_path, init_ckpt):
        if path and os.path.exists(path):
            d = torch.load(path, map_location="cpu")
            kw = d.get("model_kwargs") or {"frame_only": bool(d.get("args", {}).get("frame_only", False))}
            m = FrameScorer(**kw)
            m.load_state_dict(d["state_dict"])
            m.model_kwargs = kw
            return m
    m = FrameScorer(w_clip_init=w_clip_init)
    m.model_kwargs = {"w_clip_init": w_clip_init}
    return m


# ----------------------------------------------------------------------------- trainer side (learning)


class FrameSelectorLearner:
    """Lives in the trainer (driver). Updates p_theta from per-rollout TTRL rewards and writes the
    state file the dataloader samples from."""

    def __init__(self, cfg, frame_dist_path):
        self.cache = _Cache(_cfg_get(cfg, "cache_path", ""))
        self.state_path = _cfg_get(cfg, "state_path", "") or default_state_path(frame_dist_path)
        self.ent_coef = float(_cfg_get(cfg, "ent_coef", 1e-3))
        self.updates_per_step = int(_cfg_get(cfg, "updates_per_step", 1))
        self.learn = bool(_cfg_get(cfg, "learn", True))
        # mix_logprob: score rollouts under the distribution actually sampled from,
        # (1-eps) p_theta + eps/N, instead of p_theta alone (needed when uniform_mix is large)
        self.uniform_mix = float(_cfg_get(cfg, "uniform_mix", 0.05))
        self.mix_logprob = bool(_cfg_get(cfg, "mix_logprob", False))
        # always start from init_ckpt / CLIP prior, never from a stale state file of an earlier run
        self.model = load_model(None, _cfg_get(cfg, "init_ckpt", ""), float(_cfg_get(cfg, "w_clip_init", 50.0)))
        self.model.train()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=float(_cfg_get(cfg, "lr", 1e-4)),
                                     weight_decay=float(_cfg_get(cfg, "wd", 0.01)))
        self.step = 0
        self.save(epoch=0)

    def save(self, epoch, path=None):
        path = path or self.state_path
        tmp = path + f".tmp{os.getpid()}"
        torch.save({"state_dict": self.model.state_dict(), "model_kwargs": self.model.model_kwargs,
                    "step": self.step, "epoch": epoch}, tmp)
        os.replace(tmp, path)  # atomic: dataloader workers never see a half-written file

    def snapshot(self, epoch):
        self.save(epoch, path=os.path.splitext(self.state_path)[0] + f".ep{epoch}.pt")

    def update(self, frame_paths, prompts, rewards, epoch):
        """frame_paths: per rollout row, list of {'image': path} (the 4 frames it saw)
        prompts    : per rollout row, the chat prompt (for the question key)
        rewards    : per rollout row, TTRL majority-vote reward (0/1)
        Rows may be in any order (the trainer re-balances the batch); grouping is by question."""
        groups = {}
        for fp, pr, r in zip(frame_paths, prompts, rewards):
            paths = [x["image"] for x in fp]
            vid, q = video_id_of(paths[0]), question_text(pr)
            if vid not in self.cache.videos or q not in self.cache.questions:
                continue
            pos = self.cache.pos[vid]
            idx = [pos[p] for p in paths if p in pos]
            if len(idx) != len(paths):
                continue
            groups.setdefault((vid, q), []).append((idx, float(r)))
        groups = {k: v for k, v in groups.items() if len({len(i) for i, _ in v}) == 1}
        metrics = {"frame_selector/n_groups": len(groups)}
        if not groups:
            return metrics

        stats = []
        for _ in range(self.updates_per_step if self.learn else 0):
            loss_tot, ent_tot, n = 0.0, 0.0, 0
            self.opt.zero_grad()
            for (vid, q), rows in groups.items():
                R = torch.tensor([r for _, r in rows])
                A = R - R.mean()
                s = self.model(*self.cache.inputs(vid, q))                       # [1,N]
                p = torch.softmax(s, -1)
                ent = -(p * torch.log_softmax(s, -1)).sum()
                if A.abs().sum() == 0:      # all rollouts agree: only the entropy term
                    loss = -self.ent_coef * ent
                else:
                    S = torch.tensor([i for i, _ in rows])[None]                 # [1,G,k]
                    lp_scores = s
                    if self.mix_logprob:
                        lp_scores = torch.log((1.0 - self.uniform_mix) * p + self.uniform_mix / s.shape[-1])
                    lp = set_logprob(lp_scores, S)[0]                            # [G]
                    loss = -(A * lp).mean() - self.ent_coef * ent
                (loss / len(groups)).backward()
                loss_tot += loss.item(); ent_tot += ent.item(); n += 1
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.opt.step()
            self.step += 1
            stats.append((loss_tot / n, ent_tot / n))
        if self.learn:
            self.save(epoch)

        with torch.no_grad():
            self.model.eval()
            top4 = [torch.softmax(self.model(*self.cache.inputs(v, q)), -1)[0].topk(4).values.sum().item()
                    for v, q in groups]
            self.model.train()
        R_all = [r for rows in groups.values() for _, r in rows]
        if stats:
            metrics.update({"frame_selector/loss": stats[-1][0], "frame_selector/entropy": stats[-1][1]})
        metrics.update({"frame_selector/top4_mass": float(np.mean(top4)),
                        "frame_selector/eff_frames": float(np.exp(metrics.get("frame_selector/entropy", 0.0))),
                        "frame_selector/w_clip": self.model.w_clip.item(),
                        "frame_selector/T": self.model.log_T.exp().item(),
                        "frame_selector/reward_mean": float(np.mean(R_all)),
                        "frame_selector/step": self.step})
        return metrics
