#!/bin/bash
# TTAVid v3 - TTRL training of Qwen2.5-VL-7B on a pass@8-selected subset.
# Hyper-parameters identical to examples/videomme/qwenvl7b.sh.
#
#   bash qwenvl7b.sh --dataset videomme [--num_epochs 5 --batch_size 4 --nvotes 8 --nsamples 8] [hydra overrides...]
#
# --dataset: videomme | longvbench | scivideobench | perception | comprehension | adaptation | mmvu | videosimpleqa (open-ended)
# Expects (shipped with the repo, tag=qwenvl257b):
#   data/ttavid_v3/parquet/<dataset>_{train,test}_passk8_qwenvl257b.parquet
#
# Learnable universal frame selector (verl/trainer/ppo/frame_selector.py), off by default:
#   --frame_selector                 sample the 4 frames from p_theta(frame | CLIP frame, CLIP question, time)
#                                    and update it online with the TTRL rewards
#   --fs_init_ckpt <best.pt>         start from an offline-trained selector (default: CLIP prior softmax(50 F.q))
#   --fs_bandit_weight <lambda>      log p = log p_theta + lambda*(log bandit_t - log bandit_0)   (default 0)
#   --fs_lr <lr>                     selector learning rate (default 1e-4); --fs_lr 0 = frozen selector
#   --fs_w_clip <w>                  initial CLIP weight in softmax(w F.q) (default 50; ~5 is close to the bandit's near-uniform seed)
#   --fs_uniform_mix <eps>           sampling floor p = (1-eps) p + eps/N (default 0.05); a non-default value also corrects the update for the mix
unset VLLM_ATTENTION_BACKEND
export VLLM_USE_V1=1

EPISODE=5
DATA_TRAIN_BATCH_SIZE=4
N_VOTES_PER_PROMPT=8
N_SAMPLES_PER_PROMPT=8
DATASET=""
FRAME_SELECTOR=0
FS_INIT_CKPT=""
FS_BANDIT_WEIGHT=0.0
FS_LR=1e-4
FS_W_CLIP=50
FS_UNIFORM_MIX=0.05
TRAIN_SIZE=""     # --train_size N: train on the nested N-question subset (parquet *_ts<N>, not shipped); validation stays on all 32
NUM_FRAMES=4      # --num_frames N: frames drawn per question per epoch (data.num_frames); != 4 adds -nf<N> to the name
RANDOM_FRAMES=0   # --random_frames: uniform random frames, no CLIP prior, no selector, bandit ignored (LLM-only adaptation)
MAJ_REWARD=0      # --majority_reward: TTRL baseline reward, 0/1 = rollout answer matches the majority vote (default: TTRV frequency + entropy)
GT_REWARD=0       # --gt_reward: oracle ablation, reward = correct/incorrect against the true answer instead of the vote
SEED=""           # --seed N: data-loader shuffle + vLLM rollout seed (defaults 1 / 0); adds -seed<N> to the name
SUBSET=1          # --subset N: N-th disjoint pass@8 subset (files *_s<N>, experiment *-s<N>); 1 = the original
REMAINING_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seed)        SEED="$2"; shift 2 ;;
    --subset)      SUBSET="$2"; shift 2 ;;   # N > 1: train on the disjoint subset N (files *_s<N>)
    --dataset)     DATASET="$2"; shift 2 ;;
    --num_epochs)  EPISODE="$2"; shift 2 ;;
    --batch_size)  DATA_TRAIN_BATCH_SIZE="$2"; shift 2 ;;
    --nvotes)      N_VOTES_PER_PROMPT="$2"; shift 2 ;;
    --nsamples)    N_SAMPLES_PER_PROMPT="$2"; shift 2 ;;
    --frame_selector)   FRAME_SELECTOR=1; shift ;;
    --fs_init_ckpt)     FS_INIT_CKPT="$2"; shift 2 ;;
    --fs_bandit_weight) FS_BANDIT_WEIGHT="$2"; shift 2 ;;
    --fs_lr)            FS_LR="$2"; shift 2 ;;
    --fs_w_clip)        FS_W_CLIP="$2"; shift 2 ;;
    --fs_uniform_mix)   FS_UNIFORM_MIX="$2"; shift 2 ;;
    --train_size)       TRAIN_SIZE="$2"; shift 2 ;;
    --random_frames)    RANDOM_FRAMES=1; shift ;;
    --num_frames)       NUM_FRAMES="$2"; shift 2 ;;
    --gt_reward)        GT_REWARD=1; shift ;;
    --majority_reward)  MAJ_REWARD=1; shift ;;
    --freeze_vlm)       FREEZE_VLM=1; shift ;;   # selector-only: VLM frozen, only the frame selector learns
    *)            REMAINING_ARGS+=("$1"); shift ;;
  esac
done
[[ -z "$DATASET" ]] && { echo "❌ --dataset is required"; exit 1; }
[[ "$RANDOM_FRAMES" == "1" && "$FRAME_SELECTOR" == "1" ]] && { echo "❌ --random_frames and --frame_selector are exclusive"; exit 1; }

TAG="qwenvl257b"
BACKBONE_PATH="Qwen/Qwen2.5-VL-7B-Instruct"
VERL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"   # repo root
V3_DIR="$VERL_DIR/data/ttavid_v3"
HERE="$VERL_DIR/examples/ttavid_v3"
SUB=""; [[ "$SUBSET" != 1 ]] && SUB="_s$SUBSET"
TRAIN_FILE="${DATASET}_train_passk8_${TAG}${SUB}${TRAIN_SIZE:+_ts${TRAIN_SIZE}}"
VAL_FILE="${DATASET}_test_passk8_${TAG}${SUB}"
for f in "$V3_DIR/parquet/$TRAIN_FILE.parquet" "$V3_DIR/parquet/$VAL_FILE.parquet"; do
  [[ -f "$f" ]] || { echo "❌ missing $f (subset parquets are expected in data/ttavid_v3/parquet)"; exit 1; }
done

MAX_PROMPT_LENGTH=7524
MAX_RESPONSE_LENGTH=1024
N=1  # greedy validation
NO_GPU=${NO_GPU:-4}

EXPERIMENT_NAME="v3-ttavid-${DATASET}-${TAG}-passk8-ep${EPISODE}-lr5e-7-bs${DATA_TRAIN_BATCH_SIZE}-nvotes${N_VOTES_PER_PROMPT}-nsample${N_SAMPLES_PER_PROMPT}${TRAIN_SIZE:+-ts${TRAIN_SIZE}}"
[[ "$NUM_FRAMES" != "4" ]] && EXPERIMENT_NAME="${EXPERIMENT_NAME}-nf${NUM_FRAMES}"
NF_ARGS=(+data.num_frames=$NUM_FRAMES)
# vLLM rollout allows 10 images per prompt by default (vllm_rollout_spmd.py); raise it for more frames
(( NUM_FRAMES > 10 )) && NF_ARGS+=(+actor_rollout_ref.rollout.limit_images=$NUM_FRAMES)
FS_ARGS=()
if [[ "$RANDOM_FRAMES" == "1" ]]; then
  EXPERIMENT_NAME="${EXPERIMENT_NAME}-randomframes"
  FS_ARGS=(+data.uniform_frames=True)
fi
if [[ "$FRAME_SELECTOR" == "1" ]]; then
  FS_TAG="fsel-lr${FS_LR}-bw${FS_BANDIT_WEIGHT}"
  [[ -n "$FS_INIT_CKPT" ]] && FS_TAG="${FS_TAG}-init$(basename "$(dirname "$FS_INIT_CKPT")")"
  [[ "$FS_W_CLIP" != "50" ]] && FS_TAG="${FS_TAG}-wclip${FS_W_CLIP}"
  [[ "$FS_UNIFORM_MIX" != "0.05" ]] && FS_TAG="${FS_TAG}-mix${FS_UNIFORM_MIX}"
  EXPERIMENT_NAME="${EXPERIMENT_NAME}-${FS_TAG}"
  FS_CACHE="$V3_DIR/selector_cache/${DATASET}_${TAG}${SUB}_clip_vitb32.pt"
  [[ -n "$FS_INIT_CKPT" && ! -f "$FS_INIT_CKPT" ]] && { echo "❌ missing $FS_INIT_CKPT"; exit 1; }
  FS_LEARN=True; [[ "$FS_LR" == "0" ]] && FS_LEARN=False
  FS_ARGS=(
    +data.frame_selector.enable=True
    +data.frame_selector.cache_path=$FS_CACHE
    "+data.frame_selector.init_ckpt='$FS_INIT_CKPT'"
    +data.frame_selector.bandit_weight=$FS_BANDIT_WEIGHT
    +data.frame_selector.lr=$FS_LR
    +data.frame_selector.learn=$FS_LEARN
    +data.frame_selector.w_clip_init=$FS_W_CLIP
  )
  # a non-default floor also scores rollouts under the mixed distribution they were sampled from
  [[ "$FS_UNIFORM_MIX" != "0.05" ]] && FS_ARGS+=(
    +data.frame_selector.uniform_mix=$FS_UNIFORM_MIX
    +data.frame_selector.mix_logprob=True
  )
fi
if [[ "$GT_REWARD" == "1" ]]; then
  EXPERIMENT_NAME="${EXPERIMENT_NAME}-gtreward"
  FS_ARGS+=(+reward_model.reward_kwargs.gt_reward=True)
fi
if [[ "$MAJ_REWARD" == "1" ]]; then
  [[ "$GT_REWARD" == "1" ]] && { echo "❌ --majority_reward and --gt_reward are exclusive"; exit 1; }
  EXPERIMENT_NAME="${EXPERIMENT_NAME}-ttrlreward"
  FS_ARGS+=(+reward_model.reward_kwargs.majority_reward=True)
fi
if [[ "${FREEZE_VLM:-0}" == "1" ]]; then
  [[ "$FRAME_SELECTOR" == "1" ]] || { echo "❌ --freeze_vlm needs --frame_selector"; exit 1; }
  EXPERIMENT_NAME="${EXPERIMENT_NAME}-frozenvlm"
  FS_ARGS+=(+trainer.freeze_actor=True)
fi
[[ "$SUBSET" != 1 ]] && EXPERIMENT_NAME="${EXPERIMENT_NAME}-s${SUBSET}"
SEED_ARGS=()
if [[ -n "$SEED" ]]; then
  EXPERIMENT_NAME="${EXPERIMENT_NAME}-seed${SEED}"
  SEED_ARGS=(+data.seed=$SEED +actor_rollout_ref.rollout.seed=$SEED)
fi
OUTPUT_PREDICTIONS_DIR="$VERL_DIR/predictions/$EXPERIMENT_NAME"
FRAME_DIST_DIR="${FRAME_DIST_DIR:-$VERL_DIR/outputs/frames_distributions}"
FRAME_DIST_PATH="$FRAME_DIST_DIR/${EXPERIMENT_NAME}.npy"
mkdir -p "$HERE/logs"
LOG_FILE="$HERE/logs/$EXPERIMENT_NAME.log"

echo "=========================================="
echo "  DATASET: $DATASET   MODEL: $BACKBONE_PATH"
echo "  EPOCHS: $EPISODE  BS: $DATA_TRAIN_BATCH_SIZE  NVOTES: $N_VOTES_PER_PROMPT  NSAMPLES: $N_SAMPLES_PER_PROMPT"
echo "  TRAIN: $TRAIN_FILE   VAL: $VAL_FILE"
echo "  EXPERIMENT: $EXPERIMENT_NAME"
echo "=========================================="

FRAME_DIST_MODE=""; [[ "$RANDOM_FRAMES" == "1" ]] && FRAME_DIST_MODE="uniform"
python "$HERE/create_frame_dist_v3.py" "$FRAME_DIST_PATH" "$V3_DIR/parquet/$VAL_FILE.parquet" $FRAME_DIST_MODE || exit 1
if [[ "$FRAME_SELECTOR" == "1" ]]; then
  echo "  FRAME SELECTOR: lr=$FS_LR bandit_weight=$FS_BANDIT_WEIGHT init=${FS_INIT_CKPT:-CLIP prior}"
  # the state file of an earlier run with the same name must not be reused
  rm -f "${FRAME_DIST_PATH%.npy}.selector.pt" "${FRAME_DIST_PATH%.npy}".selector.ep*.pt
  [[ -f "$FS_CACHE" ]] || python "$HERE/build_selector_cache.py" "$FS_CACHE" \
      "$V3_DIR/parquet/$TRAIN_FILE.parquet" "$V3_DIR/parquet/$VAL_FILE.parquet" || exit 1
fi

cd "$VERL_DIR"
python -m verl.trainer.main_ppo \
  reward_model.reward_manager=ttrl \
  reward_model.reward_kwargs.n_samples_per_prompt=$N_SAMPLES_PER_PROMPT \
  reward_model.reward_kwargs.n_votes_per_prompt=$N_VOTES_PER_PROMPT \
  reward_model.reward_kwargs.mode="train" \
  data.train_files=["$V3_DIR/parquet/$TRAIN_FILE.parquet"] \
  data.val_files=["$V3_DIR/parquet/$VAL_FILE.parquet"] \
  data.max_prompt_length=$MAX_PROMPT_LENGTH \
  data.max_response_length=$MAX_RESPONSE_LENGTH \
  data.train_batch_size=$DATA_TRAIN_BATCH_SIZE \
  data.filter_overlong_prompts=True \
  data.truncation='error' \
  +data.frame_dist_path=$FRAME_DIST_PATH \
  actor_rollout_ref.model.path=$BACKBONE_PATH \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.actor.ppo_mini_batch_size=1 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.03 \
  actor_rollout_ref.actor.optim.warmup_style='cosine' \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) \
  actor_rollout_ref.actor.checkpoint.contents=['model','optimizer','extra','hf_model'] \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.ref.fsdp_config.param_offload=False \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.enforce_eager=False \
  actor_rollout_ref.rollout.free_cache_engine=False \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.85 \
  actor_rollout_ref.rollout.do_vote=True \
  actor_rollout_ref.rollout.n_vote=$N_VOTES_PER_PROMPT \
  actor_rollout_ref.rollout.n=$N_SAMPLES_PER_PROMPT \
  actor_rollout_ref.rollout.val_kwargs.do_sample=False \
  actor_rollout_ref.rollout.val_kwargs.n=$N \
  actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
  actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) \
  actor_rollout_ref.rollout.max_num_batched_tokens=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) \
  critic.optim.lr=9e-6 \
  critic.model.use_remove_padding=True \
  critic.model.path=$BACKBONE_PATH \
  critic.model.enable_gradient_checkpointing=True \
  critic.ppo_micro_batch_size_per_gpu=1 \
  critic.model.fsdp_config.param_offload=False \
  critic.model.fsdp_config.optimizer_offload=True \
  algorithm.kl_ctrl.kl_coef=0.00 \
  algorithm.adv_estimator=grpo \
  trainer.logger=['console','wandb'] \
  trainer.project_name=TTRL-verl \
  trainer.experiment_name=$EXPERIMENT_NAME \
  +trainer.output_predictions_dir=$OUTPUT_PREDICTIONS_DIR \
  trainer.n_gpus_per_node=$NO_GPU \
  trainer.nnodes=1 \
  trainer.save_freq=2000 \
  trainer.test_freq=8 \
  trainer.max_actor_ckpt_to_keep=0 \
  trainer.max_critic_ckpt_to_keep=0 \
  trainer.log_val_generations=10 \
  trainer.default_local_dir=checkpoints/$EXPERIMENT_NAME \
  trainer.total_epochs=$EPISODE "${NF_ARGS[@]}" "${FS_ARGS[@]}" "${SEED_ARGS[@]}" "${REMAINING_ARGS[@]}" 2>&1 | tee "$LOG_FILE"
exit ${PIPESTATUS[0]}
