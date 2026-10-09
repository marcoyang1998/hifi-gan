#!/usr/bin/env bash
#SBATCH -A genai_interns
# a100_dev is node-capped (QOSMaxNodePerUserLimit) whenever other jobs are
# running, and a100_genai_interns_high hits QOSMaxGRESPerUser once a couple of
# trainings are up - either way the preflight sits PENDING exactly when you want
# a quick answer. a100_genai_shared is uncapped in practice and is the right
# home for a 1 h throwaway; it rejects single-GPU jobs, so take the required 2
# and pin to one. Override with `sbatch -q ...` when the shared queue is slow.
#SBATCH -q a100_genai_shared
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH -J hfg_smoke
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# Preflight gate: proves the encoder checkpoint loads, produces finite features
# of the expected shape, and that train.py accepts them - before committing an
# 8-GPU extract and ~10 h of training. Deliberately does NOT chain to the next
# stage; run submit_pipeline.sh once this passes.

set -euo pipefail
export CUDA_VISIBLE_DEVICES=0

source /storage/home/yangxiaoyu/workspace/hifi-gan/run/pipeline_common.sh

PREFLIGHT=$EXP_ROOT/preflight
SMOKE_FEATURES=$PREFLIGHT/features   # kept off the shared feature store
# SKIP_EXTRACT=1 smoke-tests a config change against the tree the real run will
# read, so the preflight and the run see the same bytes. See pipeline_common.sh.
[[ $SKIP_EXTRACT == 1 ]] && SMOKE_FEATURES=$FEATURES_DIR
mkdir -p "$SMOKE_FEATURES" "$PREFLIGHT/checkpoints" "$LOG_DIR"
cd "$REPO"

echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none} exp=$EXP_NAME"
echo "frontend=$FRONTEND encoder=$ENCODER_CKPT bottleneck_dim=$BOTTLENECK_DIM -> ${FEATURE_DIM}-d features"
echo "config=$CONFIG skip_extract=$SKIP_EXTRACT features=$SMOKE_FEATURES"

# The gate this preflight exists for: extract emits FEATURE_DIM channels while
# train.py builds conv_pre from the config's input_channels, and the two are set
# independently. Catch the disagreement in 30 seconds rather than after the
# 8-GPU extract.
#
# For a token run those two numbers are DIFFERENT BY DESIGN: input_channels is
# conv_pre's width (512) and the tree is num_codebooks wide (8). The equivalent
# invariants are that the tree width matches num_codebooks and that the adapter
# projects back up to exactly input_channels - the latter is what keeps the
# generator body byte-identical to the continuous baseline.
if [[ $SKIP_EXTRACT == 1 ]]; then
  # No extractor ran, so FEATURE_DIM is not evidence of anything -- for a
  # wavcube tree it is the spear default (512) against a 128-d tree. Read the
  # width off the bytes instead. This is the stronger check of the two: it is
  # what the DataLoader will hand conv_pre.
  assert_features_present train-clean-100 dev-clean
  "$ENCODER_PY" - "$CONFIG" "$SMOKE_FEATURES" <<'PY' || exit 1
import glob, json, sys
from safetensors.torch import load_file

config, root = json.load(open(sys.argv[1])), sys.argv[2]
want = config["input_channels"]
paths = sorted(glob.glob(root + "/dev-clean/**/*.safetensors", recursive=True))
if not paths:
    raise SystemExit("FATAL: no dev-clean feature files under %s" % root)
shape = tuple(load_file(paths[0], device="cpu")["features"].shape)
# On-disk layout is (frames, channels); see representation_utils.load_representation.
if shape[1] != want:
    raise SystemExit(
        "FATAL: %s is %d-d but %s has input_channels=%d"
        % (paths[0], shape[1], sys.argv[1], want))
print("on-disk width OK: %s -> %s, input_channels=%d" % (paths[0], shape, want))
PY
elif [[ $EMIT == tokens ]]; then
  "$ENCODER_PY" - "$CONFIG" "$VERIFY_DIM" <<'PY' || exit 1
import json, sys
config = json.load(open(sys.argv[1]))
spec = config["unit_vocoder"]
if config["input_type"] != "tokens":
    raise SystemExit("FATAL: EMIT=tokens but %s has input_type=%r" % (sys.argv[1], config["input_type"]))
if spec["num_codebooks"] != int(sys.argv[2]):
    raise SystemExit("FATAL: num_codebooks=%s but the verify width is %s" % (spec["num_codebooks"], sys.argv[2]))
if spec["output_dim"] != config["input_channels"]:
    raise SystemExit("FATAL: unit_vocoder.output_dim=%s != input_channels=%s" % (spec["output_dim"], config["input_channels"]))
print("unit config OK: %d codebooks -> %d-d conditioning" % (spec["num_codebooks"], spec["output_dim"]))
PY
else
  CONFIG_CHANNELS=$("$ENCODER_PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['input_channels'])" "$CONFIG")
  [[ $CONFIG_CHANNELS == "$FEATURE_DIM" ]] || {
    echo "FATAL: $CONFIG has input_channels=$CONFIG_CHANNELS but BOTTLENECK_DIM=$BOTTLENECK_DIM implies $FEATURE_DIM" >&2
    exit 1
  }
fi

if [[ $SKIP_EXTRACT == 1 ]]; then
  echo "=== extraction skipped: reusing $SMOKE_FEATURES ==="
elif [[ $EMIT == tokens ]]; then
  : "${SOURCE_FEATURES_DIR:?SOURCE_FEATURES_DIR must point at the continuous tree}"
  # Mirrors the feature branch below: train-all-shuf is capped at 100 cuts, but
  # dev-clean is extracted IN FULL. train.py's --validation_num_files samples
  # speaker-balanced from the whole 2703-cut manifest, not from a prefix, so a
  # capped dev-clean leaves the validation loader looking for files that were
  # never written.
  if [[ $TOKEN_SOURCE == oracle ]]; then
    "$ENCODER_PY" export_teacher_tokens.py \
      --teacher-manifest "$CB_DIR/librispeech-train-all_with_cb.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" \
      --reference-features-dir "$SOURCE_FEATURES_DIR" \
      --output-dir "$SMOKE_FEATURES" --max-cuts 100
    "$ENCODER_PY" export_teacher_tokens.py \
      --teacher-manifest "$CB_DIR/librispeech-dev-clean-full_with_cb.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" \
      --reference-features-dir "$SOURCE_FEATURES_DIR" \
      --output-dir "$SMOKE_FEATURES"
  else
    "$ENCODER_PY" extract_mvq_tokens.py \
      --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
      --mode from-features --source-features-dir "$SOURCE_FEATURES_DIR" \
      --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" --output-dir "$SMOKE_FEATURES" \
      --max-cuts 100 --num-workers 8 --device cpu

    "$ENCODER_PY" extract_mvq_tokens.py \
      --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
      --mode from-features --source-features-dir "$SOURCE_FEATURES_DIR" \
      --input-manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" --output-dir "$SMOKE_FEATURES" \
      --num-workers 8 --device cpu
  fi

  "$ENCODER_PY" verify_spear_features.py \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
    --audio-root "$AUDIO_ROOT" --features-dir "$SMOKE_FEATURES" \
    --input-channels "$VERIFY_DIM" --expect-dtype "$VERIFY_DTYPE" \
    --codebook-size "$CODEBOOK_SIZE" \
    --max-cuts 100 --num-workers 8
elif [[ $FRONTEND == wavlm ]]; then

# --stats prints the per-channel std of what was written. READ IT: every other
# arm's input sits near 0.40, and this repo has already established that a 4x
# input-scale change puts early training in a regime conv_pre's weight norm does
# not absorb. WavLM's last layer is LayerNormed so it will not explode, but its
# scale is whatever the final LN gamma happens to be. If it lands far from 0.40,
# decide deliberately (document the confound, or make_input_stats_config.py
# --normalise-input and accept the loss of comparability) BEFORE the 253 GiB
# extract - not at step 200000.
"$ENCODER_PY" extract_wavlm_features.py \
  --wavlm-dir "$ENCODER_CKPT" --layer "$WAVLM_LAYER" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$SMOKE_FEATURES" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-cuts 100 --max-duration 100 \
  --num-workers 8 --device cuda --stats

# dev-clean IN FULL, unlike train-all-shuf above: train.py's
# --validation_num_files samples speaker-balanced from the whole 2703-cut
# manifest, not from a prefix, so a capped dev-clean leaves the validation
# loader looking for files that were never written.
"$ENCODER_PY" extract_wavlm_features.py \
  --wavlm-dir "$ENCODER_CKPT" --layer "$WAVLM_LAYER" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$SMOKE_FEATURES" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-duration 100 \
  --num-workers 8 --device cuda

"$ENCODER_PY" verify_spear_features.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --features-dir "$SMOKE_FEATURES" \
  --input-channels "$FEATURE_DIM" --frame-formula "$FRAME_FORMULA" \
  --max-cuts 100 --num-workers 8 --check-finite
else

"$ENCODER_PY" extract_spear_features.py \
  --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$SMOKE_FEATURES" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-cuts 100 --max-duration 100 \
  --num-workers 8 --bottleneck-dim "$BOTTLENECK_DIM" --encoder-arch "$ENCODER_ARCH" --device cuda

"$ENCODER_PY" extract_spear_features.py \
  --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$SMOKE_FEATURES" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-duration 100 \
  --num-workers 8 --bottleneck-dim "$BOTTLENECK_DIM" --encoder-arch "$ENCODER_ARCH" --device cuda

"$ENCODER_PY" verify_spear_features.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --features-dir "$SMOKE_FEATURES" \
  --input-channels "$FEATURE_DIM" \
  --max-cuts 100 --num-workers 8 --check-finite

fi


"$ENCODER_PY" train.py \
  --config "$CONFIG" \
  --input_training_manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --input_validation_manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
  --audio_root "$AUDIO_ROOT" --input_features_dir "$SMOKE_FEATURES" \
  --training_num_files 100 --validation_num_files 20 \
  --checkpoint_path "$PREFLIGHT/checkpoints" --training_epochs 100 \
  --max_steps 100 --stdout_interval 10 --summary_interval 10 \
  --checkpoint_interval 100 --validation_interval 100 --keep_last_k 1 \
  --noise_alpha_max "$NOISE_ALPHA_MAX"

# Synthesis. Not optional padding: inference_spear.py reads the feature tree and
# reconstructs the Generator from the checkpoint's copied config.json, so it is
# the stage where a config/loader mismatch surfaces - and in the real pipeline it
# runs only AFTER ~10 h of training. Exercise it here for 20 s instead.
"$ENCODER_PY" inference_spear.py \
  --checkpoint-file "$PREFLIGHT/checkpoints/g_00000100" \
  --input-features-dir "$SMOKE_FEATURES/dev-clean" \
  --output-dir "$PREFLIGHT/generated" --device cuda 2>&1 | tail -5

generated=$(find "$PREFLIGHT/generated" -name '*_resynthesized.wav' | wc -l)
[[ $generated -ge 1 ]] || { echo "FATAL: synthesis produced no audio" >&2; exit 1; }
echo "synthesis OK: $generated wav files"

echo "SMOKE OK date=$(date) - now run: ./run/submit_pipeline.sh $EXP_NAME $ENCODER_CKPT"
