#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_dev
#SBATCH -p a100
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=8:00:00
#SBATCH -J hfg_ckpt_sweep
#SBATCH -o /home/yangxiaoyu/workspace/unified_encoder/logs/%x_%j.log
#
# Re-score an ALREADY-TRAINED route-A vocoder at generator checkpoints other than
# the final one. No training and no feature extraction -- both are on disk.
#
# WHY. The 361M/200k arm regressed 0.17 PESQ against its own 100k counterpart
# while its vocoder trained normally (same final val mel error, 0.2463 vs 0.2460;
# same eval checkpoint g_00200000). Two readings survive: GAN run-to-run variance,
# or a trunk that is genuinely less directly invertible at 200k. Scoring several
# late checkpoints separates them -- a wide PESQ spread across 180k-200k means
# variance; a flat ~2.75 means the representation.
#
# It also answers the narrower question: g_00200000 is NOT the best checkpoint by
# validation mel error for either arm. Best surviving is g_00180000 (0.2390 for
# the 200k arm, 0.2410 for the 100k arm). The true optimum, 160k, was rotated off
# disk by keep_last_k.
#
# CAVEAT ON THE PREMISE. val_mel_error has already been shown NOT to predict
# route-A PESQ here: the two arms ended within 0.0003 of each other on mel error
# and 0.17 apart on PESQ. So a better-mel checkpoint is not guaranteed to score
# better. That is the point of measuring rather than selecting.
#
# WRITES TO A SEPARATE TREE. Output goes to $EXP_ROOT/ckpt_sweep/g_<step>/, never
# to $EXP_ROOT/evaluation/, so the canonical numbers for the arm are untouched.
# The references/ dir is reused read-only.
#
#   ARM=librispeech_salmonn2_06b_361m_lhfull_200k STEPS="150000 180000 185000 190000 195000" \
#     sbatch run/sbatch_ckpt_sweep.sh
set -uo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
ENCODER_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
FEATURES_ROOT=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface

ARM=${ARM:?set ARM to the hifi-gan experiment name}
STEPS=${STEPS:?set STEPS, space-separated generator steps e.g. "180000 190000"}

# Same dual-root resolution as submit_pipeline.sh: pre-existing arms live on home,
# arms created from 2026-09-01 on live on fsx. HOME FIRST -- must match that
# script's precedence, or an arm present in both roots gets scored out of the tree
# the pipeline did not write.
for r in /storage/home/yangxiaoyu/experiments/hifi-gan \
         /genai/fsx-project/yangxiaoyu/experiments/hifi-gan; do
  if [ -d "$r/$ARM" ]; then EXP_ROOT=$r/$ARM; break; fi
done
[ -n "${EXP_ROOT:-}" ] || { echo "FATAL: no experiment dir for $ARM" >&2; exit 1; }

EVAL_ROOT=$EXP_ROOT/evaluation
FEATURES_DIR=$FEATURES_ROOT/$ARM
CONFIG=$REPO/config_${ARM}_16k.json
[ -f "$CONFIG" ] || { echo "FATAL: missing $CONFIG" >&2; exit 1; }
[ -d "$EVAL_ROOT/references" ] || { echo "FATAL: no references/ under $EVAL_ROOT" >&2; exit 1; }

cd "$REPO"
echo "host=$(hostname) date=$(date)"
echo "arm=$ARM  steps='$STEPS'"
echo "exp_root=$EXP_ROOT"

rc=0
for step in $STEPS; do
  g=$(printf 'g_%08d' "$step")
  CKPT=$EXP_ROOT/checkpoints/$g
  OUT=$EXP_ROOT/ckpt_sweep/$g
  if [ ! -f "$CKPT" ]; then
    echo "== $g: checkpoint absent (rotated away?), skipping"; rc=1; continue
  fi
  # Belt and braces: never let OUT collide with the canonical evaluation tree.
  case "$OUT" in "$EVAL_ROOT"|"$EVAL_ROOT"/*)
    echo "FATAL: refusing to write into $EVAL_ROOT" >&2; exit 1 ;;
  esac
  mkdir -p "$OUT/generated" "$OUT/metrics"
  echo "=== $g  synthesis  $(date)"

  CUDA_VISIBLE_DEVICES=0 "$ENCODER_PY" inference_spear.py \
    --checkpoint-file "$CKPT" \
    --input-features-dir "$FEATURES_DIR/test-clean" \
    --output-dir "$OUT/generated/test-clean" --device cuda --skip-existing &
  p1=$!
  CUDA_VISIBLE_DEVICES=1 "$ENCODER_PY" inference_spear.py \
    --checkpoint-file "$CKPT" \
    --input-features-dir "$FEATURES_DIR/test-other" \
    --output-dir "$OUT/generated/test-other" --device cuda --skip-existing &
  p2=$!
  # Reap individually -- a bare `wait` reports only the last child.
  synth_ok=1
  for p in $p1 $p2; do wait "$p" || { synth_ok=0; rc=1; }; done
  [ "$synth_ok" = 1 ] || { echo "== $g: synthesis failed, not scoring"; continue; }

  for subset in test-clean test-other; do
    echo "=== $g  PESQ $subset  $(date)"
    "$MOSS_PY" evaluate_pesq.py \
      --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" --generated-dir "$OUT/generated" \
      --reference-dir "$EVAL_ROOT/references" \
      --output-jsonl "$OUT/metrics/${subset}_pesq.jsonl" \
      --output-summary "$OUT/metrics/${subset}_pesq_summary.json" \
      --visqol-pairs-csv "$OUT/metrics/${subset}_visqol_pairs.csv" \
      --config "$CONFIG" --num-workers 32 || rc=1
  done

  # ~1.2 GB of wavs per checkpoint. Kept by default so UTMOS/SIM can be added
  # later without re-synthesising; set KEEP_AUDIO=0 to reclaim as we go.
  if [ "${KEEP_AUDIO:-1}" = "0" ]; then rm -rf "$OUT/generated"; fi
done

echo "### exit=$rc  $(date)"
exit $rc
