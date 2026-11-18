#!/usr/bin/env bash
# Merge TTAVid v3 FSDP actor checkpoints (verl/checkpoints/<exp>/global_step_*/actor) into HF weights
# for lmms-eval, one CPU sbatch job per experiment. Same merger/env as the merged_eccv Qwen checkpoints.
#
#   bash tta_vid/merge_v3.sh                         # every finished v3 qwenvl7b experiment (fsel and plain)
#   bash tta_vid/merge_v3.sh --datasets "videomme"   # only these datasets
#   bash tta_vid/merge_v3.sh --local                 # merge here instead of sbatch
#
# Output: verl/merged_ckpts/merged_ttavid_v3/<dataset>/qwenvl7b[_fsel]   (skipped if config.json + weights exist)
set -uo pipefail
VERL=/mnt/lustre/work/kuehne/kqr828/WorkSpace/EduVideo/TTRVid/verl
OUT=$VERL/merged_ckpts/merged_ttavid_v3
PY=/mnt/lustre/work/kuehne/kqr828/.conda/ttrl/bin/python
HERE=/mnt/lustre/work/kuehne/kqr828/WorkSpace/MMEvals/lmms-eval/tta_vid
MODE=submit; DATASETS="videomme longvbench scivideobench perception comprehension adaptation mmvu"; WORKER=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --local) MODE=local; shift;;
    --datasets) DATASETS="$2"; shift 2;;
    --worker) WORKER="$2"; shift 2;;   # internal: "<exp>|<target>"
    *) echo "unknown arg $1" >&2; exit 1;;
  esac
done

merge() {
  local exp=$1 target=$2 step
  step=$(cat "$VERL/checkpoints/$exp/latest_checkpointed_iteration.txt")
  echo "=== merge $exp (global_step_$step) -> $target"
  HF_HOME=/mnt/lustre/work/kuehne/kqr828/.cache/huggingface "$PY" "$VERL/scripts/model_merger_qwenvl.py" --backend fsdp \
    --hf_model_path Qwen/Qwen2.5-VL-7B-Instruct \
    --local_dir "$VERL/checkpoints/$exp/global_step_$step/actor" --target_dir "$target" || return 1
  echo "$exp global_step_$step" > "$target/SOURCE.txt"
}

if [[ -n "$WORKER" ]]; then merge "${WORKER%%|*}" "${WORKER#*|}"; exit $?; fi

mkdir -p "$HERE/slurm"
for d in $DATASETS; do
  for kind in fsel plain; do
    exp="v3-ttavid-$d-qwenvl257b-passk8-ep5-lr5e-7-bs4-nvotes8-nsample8"
    [[ $kind == fsel ]] && exp="$exp-fsel-lr1e-4-bw0.0"
    target="$OUT/$d/qwenvl7b$([[ $kind == fsel ]] && echo _fsel)"
    if [[ ! -f "$VERL/checkpoints/$exp/latest_checkpointed_iteration.txt" ]]; then
      echo "--- $d/$kind: no finished checkpoint ($exp)"; continue
    fi
    if [[ -f "$target/config.json" && -n "$(ls "$target"/*.safetensors 2>/dev/null)" ]]; then
      echo "--- $d/$kind: already merged ($target)"; continue
    fi
    if [[ $MODE == local ]]; then merge "$exp" "$target"; continue; fi
    sbatch --job-name="merge-v3-$d-$kind" --partition="${SBATCH_PARTITION:-kuehne}" --nodes=1 --ntasks=1 \
      --cpus-per-task=8 --mem=96G --time=04:00:00 --output="$HERE/slurm/%x-%j.out" \
      "$HERE/merge_v3.sh" --worker "$exp|$target"
  done
done
