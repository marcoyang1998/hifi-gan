#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_dev
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=8:00:00
#SBATCH -J hfg_dev_sim
#SBATCH -o /home/yangxiaoyu/workspace/unified_encoder/logs/%x_%j.log
#
# Dev-side SIM selector: score candidate generator checkpoints on LibriSpeech
# dev-clean + dev-other so the checkpoint can be chosen WITHOUT touching test.
#
# WHY SIM. Measured over 16 (arm, subset) series / 96 checkpoints, SIM has the
# lowest normalised regret of any single selector on the WER/SIM/UTMOS group
# (0.205, vs 0.402 for "take the final checkpoint" and 0.341 for lowest
# val_mel_error). PESQ and ViSQOL are the WORST single selectors for that group
# despite having the largest spreads -- a big spread does not make a good rule.
#
# WHY DEV. best-of-N on test is selection on the reported split. A speaker-disjoint
# split-half check on the 361M arm suggested the bias is small there, but "small on
# one arm" is not an argument a reviewer has to accept. Dev features are already
# extracted for every arm, so this costs synthesis + SIM only -- no re-extraction,
# no references (SIM compares against the ORIGINAL audio, not a resampled copy),
# and no PESQ/ViSQOL.
#
# Audio is reclaimed per checkpoint by default: ~2.4 GB each, 6 checkpoints x 8
# arms would otherwise be ~115 GB against a 1 TB home quota already at 684 GB.
# Set KEEP_DEV_AUDIO=1 to retain it if you later want other dev metrics.
#
#   ARM=librispeech_salmonn2_06b_resid_b05 \
#     STEPS="150000 180000 185000 190000 195000 200000" \
#     sbatch run/sbatch_dev_sim_select.sh
set -uo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
ENCODER_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
FEATURES_ROOT=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan
SPEAR_GEN_TTS=/storage/home/yangxiaoyu/workspace/unified_encoder/spear_gen_tts
SIM_SCRIPT=$SPEAR_GEN_TTS/evaluate_sim.py
export TORCH_HOME=/genai/fsx-project/yangxiaoyu/cache/torch
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface

ARM=${ARM:?set ARM}
STEPS=${STEPS:?set STEPS}
KEEP_DEV_AUDIO=${KEEP_DEV_AUDIO:-0}
# Which speaker embedder; see pipeline_common.sh. The regret study that
# justifies SIM as the selector was run with `ecapa`, so that stays the default
# and its files stay untagged -- selecting on `wavlm-base-plus-sv` is a
# different, unvalidated rule, and its 512-d cosines are on their own scale.
SIM_EMBEDDER=${SIM_EMBEDDER:-ecapa}
case "$SIM_EMBEDDER" in
  ecapa)              SIM_TAG="" ;;
  wavlm-base-plus-sv) SIM_TAG="_wavlmsv" ;;
  *) echo "FATAL: SIM_EMBEDDER=$SIM_EMBEDDER is not one of ecapa, wavlm-base-plus-sv" >&2
     exit 1 ;;
esac
declare -A EXPECT=( [dev-clean]=2703 [dev-other]=2864 )

for r in /storage/home/yangxiaoyu/experiments/hifi-gan \
         /genai/fsx-project/yangxiaoyu/experiments/hifi-gan; do
  if [ -d "$r/$ARM" ]; then EXP_ROOT=$r/$ARM; break; fi
done
[ -n "${EXP_ROOT:-}" ] || { echo "FATAL: no experiment dir for $ARM" >&2; exit 1; }
EVAL_ROOT=$EXP_ROOT/evaluation
FEATURES_DIR=$FEATURES_ROOT/$ARM
[ -f "$SIM_SCRIPT" ] || { echo "FATAL: no SIM script" >&2; exit 1; }
for s in dev-clean dev-other; do
  [ -d "$FEATURES_DIR/$s" ] || { echo "FATAL: no $s features for $ARM" >&2; exit 1; }
done

cd "$REPO"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
echo "arm=$ARM steps='$STEPS' exp_root=$EXP_ROOT embedder=$SIM_EMBEDDER"

"$MOSS_PY" - "$SPEAR_GEN_TTS" "$SIM_EMBEDDER" <<'PY' || exit 1
import sys
sys.path.insert(0, sys.argv[1])
from wavlm_sv import ensure_embedder
print("sv", sys.argv[2], ensure_embedder(sys.argv[2]), flush=True)
PY

# Validity, not existence: a scorer that fails on every utterance still writes a
# summary and exits 0 (see the torchcodec WER bug). Count must match.
have_valid() {
  [ -f "$1" ] || return 1
  "$MOSS_PY" - "$1" "$2" <<'PY'
import json, sys
try: d = json.load(open(sys.argv[1]))
except Exception: sys.exit(1)
n = d.get("scores", {}).get("count", d.get("utterances"))
sys.exit(0 if n == int(sys.argv[2]) else 1)
PY
}

rc=0
for step in $STEPS; do
  g=$(printf 'g_%08d' "$step")
  CKPT=$EXP_ROOT/checkpoints/$g
  OUT=$EXP_ROOT/dev_select/$g
  M=$OUT/metrics
  case "$OUT" in "$EVAL_ROOT"|"$EVAL_ROOT"/*)
    echo "FATAL: refusing to write into $EVAL_ROOT" >&2; exit 1 ;;
  esac
  [ -f "$CKPT" ] || { echo "== $g: checkpoint absent, skipping"; rc=1; continue; }

  done_all=1
  for s in dev-clean dev-other; do
    have_valid "$M/${s}_sim${SIM_TAG}_summary.json" "${EXPECT[$s]}" || done_all=0
  done
  [ "$done_all" = 1 ] && { echo "== $g: SIM already valid, skipping"; continue; }
  mkdir -p "$M" "$OUT/generated"

  echo "=== $g dev synthesis $(date)"
  CUDA_VISIBLE_DEVICES=0 "$ENCODER_PY" inference_spear.py --checkpoint-file "$CKPT" \
    --input-features-dir "$FEATURES_DIR/dev-clean" \
    --output-dir "$OUT/generated/dev-clean" --device cuda --skip-existing & p1=$!
  CUDA_VISIBLE_DEVICES=1 "$ENCODER_PY" inference_spear.py --checkpoint-file "$CKPT" \
    --input-features-dir "$FEATURES_DIR/dev-other" \
    --output-dir "$OUT/generated/dev-other" --device cuda --skip-existing & p2=$!
  sok=1; for p in $p1 $p2; do wait "$p" || { sok=0; rc=1; }; done
  [ "$sok" = 1 ] || { echo "== $g: synthesis failed"; continue; }

  short=0
  for s in dev-clean dev-other; do
    n=$(find "$OUT/generated/$s" -name '*_resynthesized.wav' | wc -l)
    [ "$n" = "${EXPECT[$s]}" ] || { echo "== $g/$s: $n wavs, want ${EXPECT[$s]}"; short=1; }
  done
  [ "$short" = 0 ] || { rc=1; continue; }

  echo "=== $g dev SIM $(date)"
  for dev_subset in "0 dev-clean" "1 dev-other"; do
    set -- $dev_subset
    CUDA_VISIBLE_DEVICES=$1 "$MOSS_PY" "$SIM_SCRIPT" \
      --input-manifest "$MANIFEST_ROOT/librispeech_cuts_$2.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" --generated-dir "$OUT/generated" \
      --generated-suffix _resynthesized --max-seconds 0 \
      --embedder "$SIM_EMBEDDER" \
      --output-jsonl "$M/$2_sim${SIM_TAG}.jsonl" \
      --output-summary "$M/$2_sim${SIM_TAG}_summary.json" --device cuda &
  done
  wait
  [ "$KEEP_DEV_AUDIO" = "1" ] || rm -rf "$OUT/generated"
done

echo "### verification $(date)"
for step in $STEPS; do
  g=$(printf 'g_%08d' "$step"); M=$EXP_ROOT/dev_select/$g/metrics
  for s in dev-clean dev-other; do
    f=$M/${s}_sim${SIM_TAG}_summary.json
    if have_valid "$f" "${EXPECT[$s]}"; then
      v=$("$MOSS_PY" -c "import json;print('%.4f'%json.load(open('$f'))['scores']['mean'])")
      echo "ok   $g/$s SIM=$v"
    else
      echo "FAIL $g/$s"; rc=1
    fi
  done
done
echo "### exit=$rc $(date)"
exit $rc
