#!/usr/bin/env bash
# Evaluate the TTRVid test-time-adapted checkpoints (merged_ckpts/merged_eccv)
# with lmms-eval, one checkpoint per (model, dataset) pair.
#
# Models   : internvl3_8b  (InternVLChatModel, remote code -> lmms_eval `internvl3`)
#            qwen25vl_7b   (Qwen2.5-VL-7B          -> lmms_eval `qwen2_5_vl`)
# Datasets : perception comprehension adaptation (VideoMMMU), mmvu, scivideobench,
#            videomme, longvideobench
#
# Usage (from anywhere):
#   bash tta_vid/run.sh                       # sbatch one job per (model, dataset) -> 14 jobs
#   bash tta_vid/run.sh --local               # run all pairs sequentially on this node
#   bash tta_vid/run.sh --models qwen25vl_7b --datasets "mmvu videomme"
#   bash tta_vid/run.sh --variant base        # same grid with the un-adapted base models
#   bash tta_vid/run.sh --dry_run             # print the commands, run nothing
#   bash tta_vid/run.sh --limit 8 --local     # smoke test
#
# Environment knobs:
#   NFRAMES=32          frames per video (checkpoints were trained with train32/test32)
#   QWEN_MAX_PIXELS=602112 QWEN_MIN_PIXELS=200704   (protocol v1.2 values)
#   IVL_MAX_NUM=1       InternVL tiles per frame (1 = official InternVL video setting)
#   IVL_ATTN=eager      InternVL LLM attention: eager (in-tree) | sdpa (tta_plugin, same maths, far less memory)
#   INPUT=video         video: decode the .mp4 (NFRAMES frames) | frames: TTRVid's pre-extracted JPEGs
#                       (40/video, NFRAMES of them evenly spaced) as separate images 'Frame-k:<image>...' as in
#                       training (tasks/*_frames.yaml, frames_utils.py); results in <dataset>_frames[_prompt_<id>]
#               fsel: the same JPEGs, but the NFRAMES frames are picked per question by the TTAVid v3 learned
#                       frame selector (tasks/*_fsel.yaml, fsel_utils.py); results in <dataset>_fsel-<mode>-k<N>-<selector>
#   FSEL_CKPT=<.pt>|prior   selector for INPUT=fsel (default: the selector trained with the (model, dataset) v3 run,
#                       SELECTOR map below; prior = untrained selector = CLIP prior softmax(50 F.q))
#   FSEL_MODE=topk      topk: the NFRAMES most probable frames | sample: drawn from p_theta as in training (seeded)
#                       | random: drawn uniformly (seeded; baseline, the selector is only logged)
#   --variant v3fsel    TTAVid v3 checkpoints trained with the learned selector (merge them first: tta_vid/merge_v3.sh)
#   QWEN_IMG_MAX_PIXELS=$QWEN_MAX_PIXELS  QWEN_IMG_MIN_PIXELS=$QWEN_MIN_PIXELS   Qwen per-image limits for INPUT=frames|fsel
#                       (TTRVid training used max 25088 = 32*28*28); a non-default value is added to the dir name
#   SEED=22  NUM_GPUS=1 (data-parallel replicas per job)  RESUME=1 (0 = redo finished pairs)
#   OUT_ROOT=<repo>/tta_vid/results    layout: OUT_ROOT/<variant>/<model>/<dataset>/
#   LMMS_EVAL_ENV_BIN=<env>/bin        default: lmms_eval (transformers 4.57)
#   SBATCH_PARTITION=kuehne SBATCH_TIME=1-00:00:00 SBATCH_MEM=64G
#
# A pair counts as finished when a *_results.json exists in its output dir
# (lmms_eval can exit 0 after "Error during evaluation", so the exit code is not trusted).
set -uo pipefail

REPO=/mnt/lustre/work/kuehne/kqr828/WorkSpace/MMEvals/lmms-eval
HERE=$REPO/tta_vid
CK=/mnt/lustre/work/kuehne/kqr828/WorkSpace/EduVideo/TTRVid/verl/merged_ckpts/merged_eccv

NFRAMES="${NFRAMES:-32}"
QWEN_MAX_PIXELS="${QWEN_MAX_PIXELS:-602112}"
QWEN_MIN_PIXELS="${QWEN_MIN_PIXELS:-200704}"
QWEN_IMG_MAX_PIXELS="${QWEN_IMG_MAX_PIXELS:-$QWEN_MAX_PIXELS}"
QWEN_IMG_MIN_PIXELS="${QWEN_IMG_MIN_PIXELS:-$QWEN_MIN_PIXELS}"
IVL_MAX_NUM="${IVL_MAX_NUM:-1}"
INPUT="${INPUT:-video}"
FSEL_CKPT="${FSEL_CKPT:-}"
FSEL_MODE="${FSEL_MODE:-topk}"
IVL_ATTN="${IVL_ATTN:-eager}"     # eager = in-tree internvl3 (as approved); sdpa = tta_plugin internvl3_sdpa (avoids OOM)
SEED="${SEED:-22}"
NUM_GPUS="${NUM_GPUS:-1}"
RESUME="${RESUME:-1}"
OUT_ROOT="${OUT_ROOT:-$HERE/results}"
ENV_BIN="${LMMS_EVAL_ENV_BIN:-/mnt/lustre/work/kuehne/kqr828/.conda/lmms_eval/bin}"

# ---- prompt -------------------------------------------------------------------
#   PROMPT=default      -> each dataset's own lmms-eval prompt
#   PROMPT=ttrvid_eval  -> TTRVID_PROMPT  (letter only; this is also what an unset PROMPT means)
#   PROMPT=ttrvid_train -> TRAIN_PROMPT   (the TTRVid training prompt: summarise frames, reason, 'Answer: X';
#                          MAX_NEW_TOKENS defaults to 1024 for it, as in training)
#   PROMPT=<any text>   -> that text is the prompt. Placeholders: {question} {options} ("A. text" lines)
#                          {letters} (e.g. ABCDE). Text without {question} is treated as an instruction
#                          and appended:  <question>\n<options>\n<text>
# Override per run without editing:  PROMPT=default bash tta_vid/run.sh ...
# Applies to every dataset (tasks in tta_vid/tasks/*_tta.yaml, results in .../<dataset>_prompt_<md5>/).
# VideoMMMU open-ended items (adaptation) always keep the lmms-eval prompt.
# TTRVID_PROMPT = the MCQ prompt of the TTRVid eval (format_prompt in
# EduVideo/TTRVid/eccv/all_benchmarks/run_evalqwenvl7b_1fpsclipglbdist.py).
TTRVID_PROMPT=$'Select the best answer to the following multiple-choice question based on the video. Respond with only the letter ({letters}).\nQuestion: {question}\nChoices:\n{options}\nDo not provide any explanations. Just the letter of the correct answer.'
# TRAIN_PROMPT = the prompt stored in the TTRVid training parquets (verl/data/*/2026_cvpr/.../*_subset1.parquet).
# Not reproduced: the "Frame-N:" label before each frame (lmms-eval wrappers pass the video, not labelled images).
TRAIN_PROMPT=$'Answer the following multiple choice question based on the video. First, briefly summarize the content shown in each frame. Think step by step before answering. Finally, the last line of your response should be of the following format: \'Answer: $LETTER\' (without quotes) where LETTER is one of {letters}.\nQuestion: {question}\nChoices:\n{options}'
PROMPT="${PROMPT:-$TTRVID_PROMPT}"      # <- set here: default | ttrvid_eval | ttrvid_train | "your sentence"
case "$PROMPT" in
  ttrvid_eval)  PROMPT=$TTRVID_PROMPT ;;
  ttrvid_train) PROMPT=$TRAIN_PROMPT; MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}" ;;
esac
# MAX_NEW_TOKENS: empty = each dataset's generation_kwargs; a number overrides it (--gen_kwargs), results go to <dir>_mnt<N>
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-}"
export PROMPT TTA_PROMPT="$PROMPT"

ALL_MODELS="internvl3_8b qwen25vl_7b"
ALL_DATASETS="perception comprehension adaptation mmvu scivideobench videomme longvideobench"

# ---- dataset -> lmms_eval task ----------------------------------------------
declare -A TASK=(
  [perception]=video_mmmu_perception
  [comprehension]=video_mmmu_comprehension
  [adaptation]=video_mmmu_adaptation
  [mmvu]=mmvu_val_mc_pr_default   # MCQ only (625), same prompt/scoring as mmvu_val
  [scivideobench]=scivideobench
  [videomme]=videomme
  [longvideobench]=longvideobench_val_v
)

# ---- (model, dataset) -> adapted checkpoint ---------------------------------
# subset1 checkpoints from merged_eccv. Where two candidates exist, the newer
# per-dataset dir is used; the alternative is noted on the right.
declare -A CKPT=(
  [internvl3_8b:perception]=$CK/videommmu/perception/internvl8b_subset1
  [internvl3_8b:comprehension]=$CK/videommmu/comprehension/internvl8b_subset1   # alt: videommmu/internvl8b/comp_subset1
  [internvl3_8b:adaptation]=$CK/videommmu/adaptation/internvl8b_subset1         # alt: videommmu/internvl8b/adap_subset1
  [internvl3_8b:mmvu]=$CK/mmvu/internvl8b/v3-mmvu-internvl8b-train32-test32-mmvu_train_randomqa32_subset1-mmvu_test_randomqa32_subset1-framedistrewardmultiarmbanditbalanced-ep5-lr5e-7-bs4-nvotes8-nsample8
  [internvl3_8b:scivideobench]=$CK/scivideobench/internvl8b_subset1
  [internvl3_8b:videomme]=$CK/videomme/internvl8b_subset1
  [internvl3_8b:longvideobench]=$CK/longvideobench/subset1
  [qwen25vl_7b:perception]=$CK/videommmu/qwenvl7b/percep_subset1                # alt: videommmu/ttrv_percep_qwenvl7b
  [qwen25vl_7b:comprehension]=$CK/videommmu/qwenvl7b/comp_subset1               # alt: videommmu/ttrv_comp_qwenvl7b
  [qwen25vl_7b:adaptation]=$CK/videommmu/adaptation/qwenvl7b_subset1            # alt: videommmu/qwenvl7b/adap_subset1
  [qwen25vl_7b:mmvu]=$CK/mmvu/qwenvl7b_subset1
  [qwen25vl_7b:scivideobench]=$CK/scivideobench/qwenvl7b_subset1
  [qwen25vl_7b:videomme]=$CK/videomme/qwenvl7b_subset1
  [qwen25vl_7b:longvideobench]=$CK/longvideobench/qwenvl_7b_subset1
)
# TTAVid v3 + learned frame selector (verl/examples/ttavid_v3/run_qwenvl7b_fsel.sh), merged by tta_vid/merge_v3.sh
V3=/mnt/lustre/work/kuehne/kqr828/WorkSpace/EduVideo/TTRVid/verl/merged_ckpts/merged_ttavid_v3
FD=/mnt/lustre/work/kuehne/kqr828/WorkSpace/EduVideo/TTRVid/preprocess/frames_distributions
declare -A CKPT_V3FSEL=(
  [qwen25vl_7b:videomme]=$V3/videomme/qwenvl7b_fsel
  [qwen25vl_7b:longvideobench]=$V3/longvbench/qwenvl7b_fsel
  [qwen25vl_7b:perception]=$V3/perception/qwenvl7b_fsel
)
# the selector learned in that run (state after the last epoch)
declare -A SELECTOR=(
  [qwen25vl_7b:videomme]=$FD/v3-ttavid-videomme-qwenvl257b-passk8-ep5-lr5e-7-bs4-nvotes8-nsample8-fsel-lr1e-4-bw0.0.selector.ep4.pt
  [qwen25vl_7b:longvideobench]=$FD/v3-ttavid-longvbench-qwenvl257b-passk8-ep5-lr5e-7-bs4-nvotes8-nsample8-fsel-lr1e-4-bw0.0.selector.ep4.pt
  [qwen25vl_7b:perception]=$FD/v3-ttavid-perception-qwenvl257b-passk8-ep5-lr5e-7-bs4-nvotes8-nsample8-fsel-lr1e-4-bw0.0.selector.ep4.pt
)
declare -A BASE=(
  [internvl3_8b]=OpenGVLab/InternVL3-8B
  [qwen25vl_7b]=Qwen/Qwen2.5-VL-7B-Instruct
)

# ---- args -------------------------------------------------------------------
MODE=submit; DRY=0; VARIANT=ttt; LIMIT=""; WORKER=""
MODELS=$ALL_MODELS; DATASETS=$ALL_DATASETS
while [[ $# -gt 0 ]]; do
  case "$1" in
    --local)    MODE=local; shift;;
    --submit)   MODE=submit; shift;;
    --models)   MODELS="$2"; shift 2;;
    --datasets) DATASETS="$2"; shift 2;;
    --variant)  VARIANT="$2"; shift 2;;
    --limit)    LIMIT="$2"; shift 2;;
    --dry_run)  DRY=1; shift;;
    --worker)   WORKER="$2"; shift 2;;   # internal: "<model>:<dataset>", used by the sbatch job
    -h|--help)  sed -n '2,30p' "$0"; exit 0;;
    *) echo "error: unknown arg '$1'" >&2; exit 1;;
  esac
done
[[ "$VARIANT" == ttt || "$VARIANT" == base || "$VARIANT" == v3fsel ]] || { echo "error: --variant must be ttt, base or v3fsel" >&2; exit 1; }
for m in $MODELS;   do [[ -n "${BASE[$m]:-}" ]] || { echo "error: unknown model '$m' (use: $ALL_MODELS)" >&2; exit 1; }; done
for d in $DATASETS; do [[ -n "${TASK[$d]:-}" ]] || { echo "error: unknown dataset '$d' (use: $ALL_DATASETS)" >&2; exit 1; }; done

# datasets whose task switches to the PROMPT-driven tta task when PROMPT is set
declare -A PROMPT_TASK=(
  [perception]=video_mmmu_perception_tta
  [comprehension]=video_mmmu_comprehension_tta
  [adaptation]=video_mmmu_adaptation_tta     # open-ended items keep the lmms-eval prompt
  [mmvu]=mmvu_val_mc_tta
  [scivideobench]=scivideobench_tta
  [videomme]=videomme_tta
  [longvideobench]=longvideobench_val_v_tta
)
uses_prompt() { [[ "$PROMPT" != default && -n "${PROMPT_TASK[$1]:-}" ]]; }
# INPUT=frames: one task per dataset for every prompt (TTA_PROMPT=default -> dataset prompt + in-tree scoring)
declare -A FRAMES_TASK=(
  [perception]=video_mmmu_perception_frames
  [comprehension]=video_mmmu_comprehension_frames
  [adaptation]=video_mmmu_adaptation_frames
  [mmvu]=mmvu_val_mc_frames
  [scivideobench]=scivideobench_frames
  [videomme]=videomme_frames
  [longvideobench]=longvideobench_val_v_frames
)
# INPUT=fsel: learned frame selector picks the frames (only datasets with a trained selector)
declare -A FSEL_TASK=(
  [videomme]=videomme_fsel
  [longvideobench]=longvideobench_val_v_fsel
  [perception]=video_mmmu_perception_fsel
)
[[ "$INPUT" == video || "$INPUT" == frames || "$INPUT" == fsel ]] || { echo "error: INPUT must be video, frames or fsel" >&2; exit 1; }
[[ "$FSEL_MODE" == topk || "$FSEL_MODE" == sample || "$FSEL_MODE" == random ]] || { echo "error: FSEL_MODE must be topk, sample or random" >&2; exit 1; }
# selector checkpoint for (model, dataset): FSEL_CKPT overrides the SELECTOR map
fsel_ckpt() { if [[ -n "$FSEL_CKPT" ]]; then echo "$FSEL_CKPT"; else echo "${SELECTOR[$1:$2]:-}"; fi; }
# short selector name for dir names: prior | v3ep<K> (the map's learned selector) | md5 of a custom path
fsel_tag() {
  local c; c=$(fsel_ckpt "$1" "$2")
  if [[ "$c" == prior ]]; then echo prior
  elif [[ -z "$FSEL_CKPT" && "$c" =~ \.selector\.ep([0-9]+)\.pt$ ]]; then echo "v3ep${BASH_REMATCH[1]}"
  else printf %s "$c" | md5sum | cut -c1-6; fi
}
# dir/tag part for the input: "" for video; "_frames" (+ Qwen pixel limits when not the .mp4 ones) for frames;
# "_fsel-<mode>-k<N>-<selector>" (+ pixel limits) for fsel
input_sfx() {
  [[ "$INPUT" == frames || "$INPUT" == fsel ]] || return 0
  if [[ "$INPUT" == fsel ]]; then printf '_fsel-%s-k%s-%s' "$FSEL_MODE" "$NFRAMES" "$(fsel_tag "$1" "$2")"; else printf _frames; fi
  [[ "$1" == qwen25vl_7b && ( "$QWEN_IMG_MAX_PIXELS" != "$QWEN_MAX_PIXELS" || "$QWEN_IMG_MIN_PIXELS" != "$QWEN_MIN_PIXELS" ) ]] \
    && printf '_px%s-%s' "$QWEN_IMG_MIN_PIXELS" "$QWEN_IMG_MAX_PIXELS"
  return 0
}
# each distinct prompt text gets its own dir (<dataset>_prompt_<hash>), so resume never mixes prompts
PROMPT_ID=$(printf %s "$PROMPT" | md5sum | cut -c1-8)
out_dir()  { if uses_prompt "$2"; then echo "$OUT_ROOT/$VARIANT/$1/$2$(input_sfx "$1" "$2")_prompt_$PROMPT_ID${MAX_NEW_TOKENS:+_mnt$MAX_NEW_TOKENS}"; else echo "$OUT_ROOT/$VARIANT/$1/$2$(input_sfx "$1" "$2")"; fi; }
finished() { [[ -n "$(find "$(out_dir "$1" "$2")" -name '*_results.json' -print -quit 2>/dev/null)" ]]; }
ckpt_of()  {
  case "$VARIANT" in
    base)   echo "${BASE[$1]}" ;;
    v3fsel) echo "${CKPT_V3FSEL[$1:$2]:-}" ;;
    *)      echo "${CKPT[$1:$2]}" ;;
  esac
}

# ---- evaluate one pair (runs on a GPU node) ---------------------------------
evaluate() {
  local model=$1 ds=$2
  local ckpt task out tag
  ckpt=$(ckpt_of "$model" "$ds"); task=${TASK[$ds]}; out=$(out_dir "$model" "$ds")
  uses_prompt "$ds" && task=${PROMPT_TASK[$ds]}
  [[ "$INPUT" == frames ]] && task=${FRAMES_TASK[$ds]}
  if [[ "$INPUT" == fsel ]]; then
    task=${FSEL_TASK[$ds]:-}
    [[ -n "$task" ]] || { echo "!!! $model :: $ds -- no *_fsel task for this dataset yet" >&2; return 1; }
    local sel; sel=$(fsel_ckpt "$model" "$ds")
    [[ "$sel" == prior || -f "$sel" ]] || { echo "!!! $model :: $ds -- selector missing: '${sel}' (set FSEL_CKPT)" >&2; return 1; }
    export TTA_FSEL_CKPT=$sel TTA_FSEL_MODE=$FSEL_MODE TTA_FSEL_SEED=$SEED TTA_FSEL_CACHE=$HERE/fsel_cache/$ds
  fi
  [[ "$PROMPT" != default ]] && ! uses_prompt "$ds" && echo "WARNING: PROMPT is set but $ds has no custom-prompt task yet -> using its lmms-eval prompt" >&2
  tag="${VARIANT}_${model}_${ds}$(input_sfx "$model" "$ds")$(uses_prompt "$ds" && echo "_prompt_$PROMPT_ID")${MAX_NEW_TOKENS:+_mnt$MAX_NEW_TOKENS}_nf${NFRAMES}_seed${SEED}${LIMIT:+_limit$LIMIT}"

  if [[ "$VARIANT" != base && ! -f "$ckpt/config.json" ]]; then
    echo "!!! $model :: $ds -- checkpoint missing: '$ckpt'" >&2; return 1
  fi

  local lm args
  if [[ "$model" == internvl3_8b ]]; then
    # merged ckpts are the original remote-code InternVLChatModel format (auto_map -> OpenGVLab/InternVL3-8B),
    # so they load through `internvl3` (AutoModel, trust_remote_code), not `internvl_hf`.
    # max_num = tiles/frame (the wrapper uses min(max_num, total_max_num // num_frame)); batch size must be 1.
    lm=internvl3; [[ "$IVL_ATTN" == sdpa ]] && lm=internvl3_sdpa
    args="pretrained=$ckpt,modality=video,num_frame=$NFRAMES,max_num=$IVL_MAX_NUM,use_flash_attn=False,device_map=auto"
    # frames: images with their own '<image>' tags (wrapper keeps tags matching the image count); max_num tiles each
    [[ "$INPUT" == frames || "$INPUT" == fsel ]] && args="pretrained=$ckpt,modality=image,num_frame=$NFRAMES,max_num=$IVL_MAX_NUM,use_flash_attn=False,device_map=auto"
    export TTA_IMG_TAG=internvl
  else
    lm=qwen2_5_vl
    export FORCE_QWENVL_VIDEO_READER=torchcodec
    args="pretrained=$ckpt,max_num_frames=$NFRAMES,max_pixels=$QWEN_MAX_PIXELS,min_pixels=$QWEN_MIN_PIXELS,device_map=auto"
    # frames: image k goes where the text says '<image k>' (interleave_visuals); limits apply per image
    [[ "$INPUT" == frames || "$INPUT" == fsel ]] && args="pretrained=$ckpt,max_num_frames=$NFRAMES,max_pixels=$QWEN_IMG_MAX_PIXELS,min_pixels=$QWEN_IMG_MIN_PIXELS,interleave_visuals=True,device_map=auto"
    export TTA_IMG_TAG=qwen
  fi

  local -a launch=(python -m lmms_eval)
  [[ "$NUM_GPUS" -gt 1 ]] && launch=(accelerate launch --num_processes "$NUM_GPUS" --main_process_port $((29500 + $$ % 1000)) -m lmms_eval)
  local -a cmd=("${launch[@]}" --model "$lm" --model_args "$args" --tasks "$task" --batch_size 1
                --log_samples --log_samples_suffix "$tag" --output_path "$out" --seed "$SEED"
                ${LIMIT:+--limit "$LIMIT"} ${MAX_NEW_TOKENS:+--gen_kwargs "max_new_tokens=$MAX_NEW_TOKENS"})
  # out-of-tree MCQ-only MMVU task
  [[ "$task" == mmvu_val_mc_pr_* ]] && cmd+=(--include_path "$REPO/eval_scripts/mmvu_prompts/tasks")
  # PROMPT-driven tasks (template passed through the TTA_PROMPT env var)
  [[ "$task" == *_tta || "$task" == *_frames || "$task" == *_fsel ]] && cmd+=(--include_path "$HERE/tasks")
  export TTA_NFRAMES=$NFRAMES

  echo "=== [$VARIANT] $model :: $ds ($task) nf=$NFRAMES seed=$SEED -> $out"
  echo "    ckpt: $ckpt"
  if [[ "$DRY" == 1 ]]; then printf '   '; printf ' %q' "${cmd[@]}"; echo; return 0; fi

  mkdir -p "$out"
  # per-question selected frames + p_theta (appended; cleared so a rerun does not mix runs)
  [[ "$INPUT" == fsel ]] && { export TTA_FSEL_LOG=$out/fsel_selection${LIMIT:+_limit$LIMIT}.jsonl; rm -f "$TTA_FSEL_LOG"; }
  export HF_HOME="${HF_HOME:-/mnt/lustre/work/kuehne/kqr828/.cache/huggingface}"
  [[ "$lm" == internvl3_sdpa ]] && export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" LMMS_EVAL_PLUGINS=tta_plugin
  export LMMS_EVAL_DATASETS_CACHE="${LMMS_EVAL_DATASETS_CACHE:-$HF_HOME/datasets}"
  export PATH="$ENV_BIN:$PATH"
  cd "$REPO" || return 1
  "${cmd[@]}"
  local rc=$?
  # refresh the TTAVid v3 table (EduVideo/TTRVid/notes/results.md); never fails the eval
  [[ "$INPUT" == fsel ]] && { python "$HERE/tables/make_v3_table.py" || echo "WARNING: make_v3_table.py failed" >&2; }
  if finished "$model" "$ds"; then echo "+++ $model :: $ds done"; return 0; fi
  echo "!!! $model :: $ds -- no *_results.json (rc=$rc)" >&2; return 1
}

# ---- worker entry (inside an sbatch job) ------------------------------------
if [[ -n "$WORKER" ]]; then
  evaluate "${WORKER%%:*}" "${WORKER#*:}"; exit $?
fi

# ---- driver -----------------------------------------------------------------
echo "tta_vid eval: input=$INPUT variant=$VARIANT mode=$MODE models=[$MODELS] datasets=[$DATASETS] nf=$NFRAMES seed=$SEED out=$OUT_ROOT/$VARIANT"
mkdir -p "$HERE/slurm"
fails=0
for m in $MODELS; do
  for d in $DATASETS; do
    if [[ "$RESUME" == 1 ]] && finished "$m" "$d" && [[ -z "$LIMIT" ]]; then
      echo "--- [$VARIANT] $m :: $d -- SKIP (results exist)"; continue
    fi
    if [[ "$MODE" == local ]]; then
      evaluate "$m" "$d" || fails=$((fails + 1))
      continue
    fi
    # forward the knobs so the job sees the same settings as this shell
    sb=(sbatch --job-name="tta-${m%%_*}-$d" --partition="${SBATCH_PARTITION:-kuehne}"
        --nodes=1 --ntasks=1 --gres=gpu:"$NUM_GPUS" --cpus-per-task=$((8 * NUM_GPUS))
        --mem="${SBATCH_MEM:-64G}" --time="${SBATCH_TIME:-1-00:00:00}"
        --output="$HERE/slurm/%x-%j.out"
        --export=ALL,NFRAMES=$NFRAMES,QWEN_MAX_PIXELS=$QWEN_MAX_PIXELS,QWEN_MIN_PIXELS=$QWEN_MIN_PIXELS,IVL_MAX_NUM=$IVL_MAX_NUM,IVL_ATTN=$IVL_ATTN,INPUT=$INPUT,QWEN_IMG_MAX_PIXELS=$QWEN_IMG_MAX_PIXELS,QWEN_IMG_MIN_PIXELS=$QWEN_IMG_MIN_PIXELS,MAX_NEW_TOKENS=$MAX_NEW_TOKENS,SEED=$SEED,NUM_GPUS=$NUM_GPUS,OUT_ROOT=$OUT_ROOT,LMMS_EVAL_ENV_BIN=$ENV_BIN,FSEL_CKPT=$FSEL_CKPT,FSEL_MODE=$FSEL_MODE
        "$HERE/run.sh" --worker "$m:$d" --variant "$VARIANT" ${LIMIT:+--limit "$LIMIT"})
    if [[ "$DRY" == 1 ]]; then
      evaluate "$m" "$d"; printf '    submit:'; printf ' %q' "${sb[@]}"; echo
    else
      "${sb[@]}" || fails=$((fails + 1))
    fi
  done
done
[[ "$fails" -eq 0 ]] || { echo "$fails pair(s) failed" >&2; exit 1; }
