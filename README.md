# TTAVid v3.1

[Project page](https://soumyasj.github.io/tta-vid/)

Test-time adaptation of video LLMs with TTRL-style rewards and a learnable frame selector, built on
[verl](https://github.com/volcengine/verl). This repository contains the training code and the
ready-made 32-question test-time subsets. Subset selection (candidate pools, pass@8 probe, selection)
is not part of this repository: the subsets are taken as given.

## Layout

| path | content |
|---|---|
| `verl/` | the verl package with the TTAVid changes (frame selector, TTRL/TTRV reward managers, open-ended verifier) |
| `examples/ttavid_v3/qwenvl7b.sh`, `internvl8b.sh` | training launchers for Qwen2.5-VL-7B and InternVL3-8B |
| `examples/ttavid_v3/train.sbatch` | the same as one 4-GPU SLURM job |
| `examples/ttavid_v3/create_frame_dist_v3.py` | initial CLIP frame distribution for a subset (called by the launchers) |
| `examples/ttavid_v3/build_selector_cache.py` | frozen CLIP features for the frame selector (called by the launchers) |
| `data/ttavid_v3/parquet/` | the subsets |
| `scripts/model_merger_qwenvl.py` | merge an FSDP checkpoint into HF weights |
| `eval/lmms_eval_tta_vid/` | lmms-eval scripts used for evaluation (see its README; paths there are site-specific) |

## Subsets

`data/ttavid_v3/parquet/<dataset>_{train,test}_passk8_<tag>[_s2].parquet`, 32 questions each.
Train and test hold the same 32 questions (test-time adaptation).

- Datasets: `videomme`, `longvbench`, `scivideobench`, `mmvu`, `perception`, `comprehension`, `adaptation`
  (the three VideoMMMU tracks), and `videosimpleqa` (open-ended).
- Tags: `qwenvl257b` (Qwen/Qwen2.5-VL-7B-Instruct), `internvl38b` (OpenGVLab/InternVL3-8B). The subsets are
  model-specific.
- `_s2` is a second subset, disjoint from the first (`--subset 2`). There is no `_s2` for
  `videosimpleqa` / `internvl38b`.

### Frames

The frames are not included. Each row lists 40 pre-extracted JPEG frames per video as absolute paths
(column `images`) under `/mnt/lustre/work/kuehne/kqr828/data/EduVideo`. To use another location:

```bash
python rewrite_frame_root.py /path/to/frames
```

The folder name of a video (the parent directory of its frames) is used as the video key, so keep the
directory structure below the root unchanged.

## Setup

```bash
pip install -e .
```

Qwen2.5-VL needs transformers 4.51 (with 4.52 the FSDP to vLLM 0.8.3 weight sync fails); InternVL3 needs
transformers >= 4.52. Use one environment per model.

## Training

Run from anywhere; 4 GPUs are expected (`NO_GPU=<n>` to change).

```bash
# v3.1 setting: learned frame selector, lr 1e-4
bash examples/ttavid_v3/qwenvl7b.sh --dataset videomme --num_epochs 5 --batch_size 4 --nvotes 8 --nsamples 8 \
  --frame_selector --fs_lr 1e-4 --fs_bandit_weight 0.0

# as a SLURM job, from the repo root
sbatch --export=ALL,MODEL=qwenvl7b,DATASET=videomme,TRAIN_ARGS="--frame_selector --fs_lr 1e-4 --fs_bandit_weight 0.0" \
  examples/ttavid_v3/train.sbatch
```

Options are documented at the top of each launcher. `qwenvl7b.sh` additionally supports `--seed`,
`--num_frames`, `--random_frames`, `--majority_reward` (TTRL 0/1 reward instead of the default TTRV
frequency and entropy reward), `--gt_reward` and `--freeze_vlm`; `internvl8b.sh` does not have these yet.

Outputs (all git-ignored): `outputs/frames_distributions/<experiment>.npy` and selector state,
`data/ttavid_v3/selector_cache/`, `checkpoints/<experiment>/`, `predictions/<experiment>/`,
`examples/ttavid_v3/logs/<experiment>.log`, and wandb project `TTRL-verl`.
