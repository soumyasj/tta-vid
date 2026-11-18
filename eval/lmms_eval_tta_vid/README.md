# TTAVid evaluation (lmms-eval)

Snapshot of `MMEvals/lmms-eval/tta_vid` — the lmms-eval scripts, task configs and model plugin
used to evaluate TTAVid checkpoints. It must sit inside an lmms-eval checkout as `tta_vid/` to run
(paths in `run.sh` point to `/mnt/lustre/work/kuehne/kqr828/WorkSpace/MMEvals/lmms-eval/tta_vid`).

- `run.sh`          — submit evals (e.g. `bash tta_vid/run.sh --variant v3fsel --models qwen25vl_7b --datasets videomme --local`)
- `merge_v3.sh`     — merge v3 FSDP checkpoints to HF format
- `tasks/`          — lmms-eval task yamls (`*_tta`, `*_frames`, `*_fsel`) and utils
- `tta_plugin/`     — custom model wrappers (InternVL3 SDPA)
- `tables/`         — result tables and scripts that build them
- `qualitative.py`  — qualitative examples

Not included: `fsel_cache/` (selector caches), `results/`, `slurm/` logs.

In this repository the snapshot lives in `eval/lmms_eval_tta_vid/`. `run.sh`, `merge_v3.sh`, the task yamls and `fsel_utils.py`
still contain the absolute paths of the original setup (lmms-eval checkout, merged checkpoints, frames, conda envs);
adjust them before use.
