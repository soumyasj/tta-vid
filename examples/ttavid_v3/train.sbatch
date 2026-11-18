#!/bin/bash
# TTAVid v3.1 training on a ready-made 32-question subset (data/ttavid_v3/parquet), one 4-GPU job.
#
#   sbatch --export=ALL,MODEL=qwenvl7b,DATASET=videomme examples/ttavid_v3/train.sbatch
#   MODEL   : qwenvl7b | internvl8b
#   DATASET : videomme | longvbench | scivideobench | perception | comprehension | adaptation | mmvu | videosimpleqa
#   optional: SUBSET=N (default 1; 2 = the second, disjoint subset, files *_s2)
#             TRAIN_ARGS="..." extra args for <MODEL>.sh
#             CONDA_ENV=<env name or path> (activated if set; Qwen2.5-VL needs transformers 4.51, InternVL3 >= 4.52)
#             REPO=<repo root> (default: the directory sbatch was called from)
#   v3.1 setting (learned frame selector):  TRAIN_ARGS="--frame_selector --fs_lr 1e-4 --fs_bandit_weight 0.0"
#
#SBATCH -J ttavid-v3
#SBATCH --ntasks=1
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:4
#SBATCH --time=2-00:00:00
set -o pipefail
MODEL=${MODEL:-qwenvl7b}
DATASET=${DATASET:-videomme}
SUBSET=${SUBSET:-1}
REPO=${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}
HERE=$REPO/examples/ttavid_v3
[[ -f "$HERE/$MODEL.sh" ]] || { echo "no $HERE/$MODEL.sh: submit from the repo root or set REPO"; exit 1; }

if [[ -n "${CONDA_ENV:-}" ]]; then source ~/.bashrc; conda activate "$CONDA_ENV"; fi
echo "python: $(which python)"
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn  # verl imports touch CUDA before vLLM forks
nvidia-smi
echo "=== MODEL=$MODEL  DATASET=$DATASET  SUBSET=$SUBSET  job=${SLURM_JOB_ID:-local}  node=$(hostname)"

# no `ray stop --force` here: it would kill every Ray cluster of this user on the node.
bash "$HERE/$MODEL.sh" --dataset "$DATASET" --num_epochs 5 --batch_size 4 --nvotes 8 --nsamples 8 --subset "$SUBSET" ${TRAIN_ARGS:-}
rc=$?
echo "=== training exit code: $rc"
exit $rc
