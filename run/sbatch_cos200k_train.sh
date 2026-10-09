#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=72:00:00
#SBATCH --requeue
#SBATCH -J hfg_cos200k_train
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log
#
# Candidate new C0: the route-A vocoder from scratch at GLOBAL batch 256 with a
# real lr schedule -- 5k linear warmup to 2e-4, cosine to 2e-5 at 200k steps.
# See PLAN_lr_schedule_new_c0.md for why. In one sentence: every arm to date ran
# an ExponentialLR stepped once per DATA EPOCH, which over a 200k-step run is 11
# ticks of gamma=0.999 and 1.09% of total decay, i.e. a flat lr; and neither C0
# nor its continuation had converged when they stopped.
#
# PARAMETERISED BY $ARM, defaulting to the 95M/512-d arm this was written for.
# The 1024-d 361M counterpart is the same recipe on a different feature tree:
#
#   sbatch --export=ALL,ARM=librispeech_361mlhgvmvq01big_cos200k \
#          -J hfg_361m_cos200k_train run/sbatch_cos200k_train.sh
#
# Everything the two arms differ in lives in the config and the feature tree, so
# nothing below is arm-specific except the name. The generator param count is
# NOT asserted here precisely because it legitimately differs: 33,153,794 at
# 512-d against 35,906,306 at 1024-d (conv_pre is (768,1024,7)).
#
# Training only. Score it afterwards with the UNMODIFIED evaluation chain:
#   EXP_NAME=$ARM ENCODER_CKPT=<that arm's encoder> SKIP_EXTRACT=1 \
#     ./run/submit_pipeline.sh ... train_eval
# which skips training once g_00200000 exists and runs the six-metric table.
#
# THREE THINGS THAT WOULD WASTE THIS RUN, all checked below before any compute:
#
#   batch_size in the config is the GLOBAL batch -- train.py divides it by the
#   GPU count. Writing 32 there because the target is "32 per rank" yields a
#   global batch of 32 on 8 GPUs, 8x too small, and does not error.
#
#   --training_epochs. At batch 256 a 200k-step run is 182 data epochs, against
#   11 at the oracle's batch 16. The existing pipeline passes 20, which would
#   stop this run at ~22k steps having exited 0.
#
#   The checkpoint retention defaults delete early checkpoints, and the early
#   part of the curve is exactly where the batch/schedule jump lives.
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export TORCH_NCCL_TIMEOUT=3600

ARM=${ARM:-librispeech_s2residb05big_cos200k}
REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
FEATURES=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan/$ARM
ROOT=/genai/fsx-project/yangxiaoyu/experiments/hifi-gan/$ARM
CONFIG=$REPO/config_${ARM}_16k.json

MAX_STEPS=200000
WARMUP_STEPS=5000
PEAK_LR=2e-4
FINAL_RATIO=0.1
WANT_GPUS=8
WANT_BATCH=256

mkdir -p "$ROOT/checkpoints" "$ROOT/logs"
cd "$REPO"

echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none} restarts=${SLURM_RESTART_COUNT:-0}"
echo "arm=$ARM root=$ROOT"

# ------------------------------------------------------------- pre-flight
for path in "$CONFIG" "$FEATURES" "$MANIFEST_ROOT" "$AUDIO_ROOT"; do
  [[ -e $path ]] || { echo "FATAL: missing $path" >&2; exit 1; }
done
# -L: FEATURES is a symlink at the shared route-A tree, so every arm in the
# family trains on byte-identical inputs.
for split in train-clean-100 train-clean-360 train-other-500 dev-clean; do
  [[ -d $FEATURES/$split ]] || { echo "FATAL: $FEATURES/$split missing" >&2; exit 1; }
done

ngpu=$(nvidia-smi -L | wc -l)
# -i 0 rather than a `| head -1`: under `set -o pipefail` head closes the pipe,
# nvidia-smi takes SIGPIPE and the whole script dies three seconds in.
nvidia-smi -i 0 --query-gpu=name,memory.total --format=csv,noheader
batch=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['batch_size'])" "$CONFIG")
lr=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['learning_rate'])" "$CONFIG")
echo "gpus=$ngpu config batch_size=$batch (GLOBAL) learning_rate=$lr"
[[ $ngpu == "$WANT_GPUS" ]] || { echo "FATAL: $ngpu GPUs visible, want $WANT_GPUS" >&2; exit 1; }
[[ $batch == "$WANT_BATCH" ]] || {
  echo "FATAL: config batch_size=$batch, want $WANT_BATCH. It is the GLOBAL batch." >&2; exit 1; }
(( batch % ngpu == 0 )) || { echo "FATAL: $batch not divisible by $ngpu" >&2; exit 1; }
echo "=> $(( batch / ngpu )) segments per rank; expect 'Batch size per GPU : $(( batch / ngpu ))' below"

# 182 epochs at this batch, so the 300 below is headroom, not a bound. Stated
# here so the arithmetic is visible in the log rather than buried in a flag.
epochs_needed=$(( MAX_STEPS * batch / 281234 + 1 ))
echo "=> ~$epochs_needed data epochs needed for $MAX_STEPS steps at batch $batch"

if [[ -n $(ls "$ROOT/checkpoints"/do_* 2>/dev/null) ]]; then
  echo "=> resuming; newest pair:"; ls -1 "$ROOT/checkpoints"/do_* | tail -1
else
  echo "=> fresh start (no do_ checkpoints in $ROOT/checkpoints)"
fi

# ---------------------------------------------------------------- train
# checkpoint_interval 5000 with milestone_interval 10000 and keep_last_k 5:
# every 10k checkpoint is retained for the whole run (that is the dev sweep's
# grid, and the early curve is the interesting part), while the 5k offsets give
# a requeue at most ~1.2 h of lost work instead of ~2.4 h.
"$PY" train.py \
  --config "$CONFIG" \
  --input_training_manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --input_validation_manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
  --audio_root "$AUDIO_ROOT" \
  --input_features_dir "$FEATURES" \
  --validation_num_files 200 \
  --validation_seed 1234 \
  --checkpoint_path "$ROOT/checkpoints" \
  --training_epochs 300 \
  --max_steps "$MAX_STEPS" \
  --stdout_interval 50 \
  --summary_interval 100 \
  --checkpoint_interval 5000 \
  --validation_interval 5000 \
  --keep_last_k 5 \
  --milestone_interval 10000 \
  --lr-schedule cosine \
  --lr-peak "$PEAK_LR" \
  --lr-warmup-steps "$WARMUP_STEPS" \
  --lr-final-ratio "$FINAL_RATIO"

target=$ROOT/checkpoints/g_$(printf '%08d' "$MAX_STEPS")
[[ -f $target ]] || { echo "FATAL: $target missing after training" >&2; exit 1; }
echo "training complete: $target date=$(date)"
