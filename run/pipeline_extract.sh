#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH -J hfg_extract
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# The 8 GPUs above are for EMIT=features, where the Zipformer forward dominates.
#
# EMIT=tokens is much cheaper per frame - --from-features is one 512x2048 matmul
# and the oracle path is pure HDF5 reads - but it still reads the whole 174 GB
# representation tree, so it wants PARALLELISM more than it wants FLOPs.
# a100_genai_shared schedules almost immediately (it is uncapped in practice,
# unlike a100_genai_interns_high's QOSMaxGRESPerUser), so 4 GPUs there is the
# right shape: 4 ranks of parallel fsx IO with the matmul essentially free.
#
#   SBATCH_EXTRA="-q a100_genai_shared --gres=gpu:a100:4 -c 32 --mem=128G --time=4:00:00" \
#   EMIT=tokens ... ./run/submit_pipeline.sh <exp>_units <ckpt>
#
# Measured on 286,808 cuts / 971 h of audio: 52 min at ONE rank (the accidental
# single-GPU-less configuration this comment used to recommend), so expect
# roughly a quarter of that at 4.

set -euo pipefail
source /storage/home/yangxiaoyu/workspace/hifi-gan/run/pipeline_common.sh

mkdir -p "$FEATURES_DIR" "$LOG_DIR"
cd "$REPO"

echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none} exp=$EXP_NAME"
echo "frontend=$FRONTEND encoder=$ENCODER_CKPT bottleneck_dim=$BOTTLENECK_DIM -> ${FEATURE_DIM}-d features"

TRAIN_MANIFESTS=(
  "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz"
  "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz"
  "$MANIFEST_ROOT/librispeech_cuts_dev-other.jsonl.gz"
)

if [[ $EMIT == tokens ]]; then
  # extract_spear_features.py MUST NOT run here. FEATURES_DIR is the token tree,
  # and its valid_output would see I16 where it expects BF16, judge every token
  # file invalid, re-extract all 281,241 cuts and os.replace each (T,8) int16
  # file with a (T,512) bf16 one - destroying the tree in place rather than
  # merely ignoring it.
  echo "=== token derivation (source=$TOKEN_SOURCE) ==="
  MANIFEST_ARGS=()
  for manifest in "${TRAIN_MANIFESTS[@]}"; do MANIFEST_ARGS+=(--input-manifest "$manifest"); done

  # Rank count and device. GPUs are not needed for the arithmetic, but one rank
  # per GPU is how the work gets sharded, and the win is parallel fsx reads over
  # the 174 GB representation tree. Falling back to 1 here is what silently made
  # the first token extraction single-process, so say out loud which it is.
  TOKEN_NPROC=${SLURM_GPUS_ON_NODE:-0}
  if [[ ${TOKEN_NPROC:-0} -ge 1 ]]; then
    TOKEN_DEVICE=cuda
  else
    # No GPUs in the allocation: shard across CPU ranks instead of collapsing to
    # one. Cap it so the ranks do not contend on the same fsx mount.
    TOKEN_NPROC=$(( ${SLURM_CPUS_PER_TASK:-8} / 8 ))
    [[ $TOKEN_NPROC -ge 1 ]] || TOKEN_NPROC=1
    [[ $TOKEN_NPROC -le 8 ]] || TOKEN_NPROC=8
    TOKEN_DEVICE=cpu
  fi
  echo "token extraction: $TOKEN_NPROC ranks on $TOKEN_DEVICE"

  if [[ $TOKEN_SOURCE == oracle ]]; then
    # The -full dev manifests, not the plain ones: the originals were extracted
    # under a 31 s ceiling and are short 9 dev-clean and 6 dev-other cuts, one of
    # which is in the vocoder's 200-utterance validation sample.
    #
    # Sharded over the same rank count. This path is HDF5 reads and safetensors
    # writes with no arithmetic at all, so the device is irrelevant to it - only
    # the rank count matters (71 min serial over 286,808 cuts).
    "$ENCODER_PY" -m torch.distributed.run --standalone \
      --nproc_per_node="$TOKEN_NPROC" \
      export_teacher_tokens.py \
      --teacher-manifest "$CB_DIR/librispeech-train-all_with_cb.jsonl.gz" \
      --teacher-manifest "$CB_DIR/librispeech-dev-clean-full_with_cb.jsonl.gz" \
      --teacher-manifest "$CB_DIR/librispeech-dev-other-full_with_cb.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" \
      --reference-features-dir "$SOURCE_FEATURES_DIR" \
      --output-dir "$FEATURES_DIR"
  else
    : "${SOURCE_FEATURES_DIR:?SOURCE_FEATURES_DIR must point at the continuous tree}"
    # predicted -> the SALMONN-2-trained classification heads;
    # quantizer  -> a quantizer fitted to this encoder's own representation.
    TOKENIZER_ARGS=(--tokenizer head)
    [[ $TOKEN_SOURCE == quantizer ]] && TOKENIZER_ARGS=(--tokenizer quantizer --quantizer-path "$QUANTIZER_PATH")
    "$ENCODER_PY" -m torch.distributed.run --standalone \
      --nproc_per_node="$TOKEN_NPROC" \
      extract_mvq_tokens.py \
      --checkpoint "$ENCODER_CKPT" \
      --encoder-repo "$ENCODER_REPO" \
      "${TOKENIZER_ARGS[@]}" \
      --mode from-features \
      --source-features-dir "$SOURCE_FEATURES_DIR" \
      "${MANIFEST_ARGS[@]}" \
      --audio-root "$AUDIO_ROOT" \
      --output-dir "$FEATURES_DIR" \
      --num-workers 8 --device "$TOKEN_DEVICE"
  fi

  submit_next pipeline_verify.sh >/dev/null
  echo "complete date=$(date)"
  exit 0
fi

# Derive the rank count from the allocation rather than hardcoding 8: the caller
# may shrink --gres via SBATCH_EXTRA when near the per-user GPU cap, and a
# mismatch here starts ranks with no GPU (they fail immediately).
NPROC=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}
[[ ${NPROC:-0} -ge 1 ]] || { echo "FATAL: no GPUs visible" >&2; exit 1; }
echo "using $NPROC GPUs for extraction"

if [[ $FRONTEND == wavlm ]]; then
  # A plain HuggingFace WavLM. One forward per utterance (see wavlm_encoder), so
  # this is launch-latency-bound rather than FLOP-bound and does not need 8 GPUs:
  #   SBATCH_EXTRA="--gres=gpu:a100:4 -c 32 --mem=256G --time=3:00:00"
  # The 768-d tree is ~253 GiB, so fsx write bandwidth is the real limit.
  "$ENCODER_PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
    extract_wavlm_features.py \
    --wavlm-dir "$ENCODER_CKPT" \
    --layer "$WAVLM_LAYER" \
    --input-manifest "${TRAIN_MANIFESTS[0]}" \
    --input-manifest "${TRAIN_MANIFESTS[1]}" \
    --input-manifest "${TRAIN_MANIFESTS[2]}" \
    --audio-root "$AUDIO_ROOT" \
    --output-dir "$FEATURES_DIR" \
    --output-format safetensors \
    --storage-dtype bfloat16 \
    --inference-dtype bfloat16 \
    --max-duration 300 \
    --num-workers 8 \
    --device cuda
else
"$ENCODER_PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
  extract_spear_features.py \
  --checkpoint "$ENCODER_CKPT" \
  --encoder-repo "$ENCODER_REPO" \
  --input-manifest "${TRAIN_MANIFESTS[0]}" \
  --input-manifest "${TRAIN_MANIFESTS[1]}" \
  --input-manifest "${TRAIN_MANIFESTS[2]}" \
  --audio-root "$AUDIO_ROOT" \
  --output-dir "$FEATURES_DIR" \
  --output-format safetensors \
  --storage-dtype bfloat16 \
  --inference-dtype bfloat16 \
  --max-duration 300 \
  --num-workers 8 \
  --bottleneck-dim "$BOTTLENECK_DIM" --encoder-arch "$ENCODER_ARCH" \
  --device cuda
fi

submit_next pipeline_verify.sh >/dev/null
echo "complete date=$(date)"
