#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_dev
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH -J hfg_simfine
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# Is the SIM drop at resid_b05's 200k checkpoint a TREND or a BAD DRAW?
#
# The four-point sweep found the only non-monotonic STOI/UTMOS/SIM series in the
# whole 2-arm study: librispeech_salmonn2_06b_resid_b05_200k, test-clean SIM,
# 150k -> 200k. It is not sampling noise -- paired over the same 2620 utterances
# the delta is -0.01170 (se 0.00061, t = -19.3) with 62.4% of utterances worse,
# against +22.9 and +31.0 for the two preceding transitions on that same series.
#
# Two readings with opposite consequences:
#   TREND     SIM genuinely degrades over the last 50k -> stop this arm at 150k.
#   BAD DRAW  SIM is just jittery at this scale and 200k happened to land low
#             -> the 150k/200k pair says nothing and checkpoint choice on SIM is
#                unsafe generally.
#
# The intermediate saves (180k/185k/190k/195k) discriminate: a monotone decline
# across them is a trend, a scatter spanning the 0.8851-0.8968 range is jitter.
#
# SIM ONLY, test-clean ONLY -- the question is entirely about that one series,
# and the other scorers would triple the runtime to re-answer nothing. Deliberately
# NOT wired into sweep_vocoder_steps.sh: that script's contract is a complete
# 12-summary aggregate per step, and emitting steps carrying one metric would make
# evaluation_steps/ a mix of complete and partial points keyed the same way.
# Results land in sim_fine/ instead, which is separate from evaluation_steps/.

set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
ENCODER_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
EXPROOT=/storage/home/yangxiaoyu/experiments/hifi-gan
FEATROOT=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan
SIM_SCRIPT=/storage/home/yangxiaoyu/workspace/unified_encoder/spear_gen_tts/evaluate_sim.py

export TORCH_HOME=/genai/fsx-project/yangxiaoyu/cache/torch
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface

EXP_NAME=${EXP_NAME:-librispeech_salmonn2_06b_resid_b05_200k}
STEPS=${STEPS:-"180000 185000 190000 195000"}
SUBSET=${SUBSET:-test-clean}
# Which speaker embedder; see pipeline_common.sh. `ecapa` is the default and
# keeps the untagged filenames -- the 0.8851-0.8968 range this script exists to
# resolve is on that embedder's scale, and wavlm-base-plus-sv's is not.
SIM_EMBEDDER=${SIM_EMBEDDER:-ecapa}
case "$SIM_EMBEDDER" in
  ecapa)              SIM_TAG="" ;;
  wavlm-base-plus-sv) SIM_TAG="_wavlmsv" ;;
  *) echo "FATAL: SIM_EMBEDDER=$SIM_EMBEDDER is not one of ecapa, wavlm-base-plus-sv" >&2
     exit 1 ;;
esac

EXP_ROOT=$EXPROOT/$EXP_NAME
FEATURES_DIR=$FEATROOT/$EXP_NAME/$SUBSET
OUT=$EXP_ROOT/sim_fine
mkdir -p "$OUT"

cd "$REPO"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
echo "exp=$EXP_NAME subset=$SUBSET steps=$STEPS embedder=$SIM_EMBEDDER"
[[ -f $SIM_SCRIPT ]] || { echo "FATAL: no $SIM_SCRIPT" >&2; exit 1; }

"$MOSS_PY" - "$(dirname "$SIM_SCRIPT")" "$SIM_EMBEDDER" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from wavlm_sv import ensure_embedder
print("SIM embedder {}: {}".format(sys.argv[2], ensure_embedder(sys.argv[2])), flush=True)
PY

for STEP in $STEPS; do
  CKPT=$EXP_ROOT/checkpoints/g_$(printf '%08d' "$STEP")
  [[ -f $CKPT ]] || { echo "FATAL: missing $CKPT" >&2; exit 1; }
  SUM=$OUT/${SUBSET}_step$(printf '%08d' "$STEP")_sim${SIM_TAG}_summary.json
  if [[ -f $SUM ]]; then echo "=== SKIP $STEP (summary exists)"; continue; fi

  GEN=$OUT/_scratch_$(printf '%08d' "$STEP")
  echo "=== synthesis $STEP: $(date) ==="
  "$ENCODER_PY" inference_spear.py \
    --checkpoint-file "$CKPT" \
    --input-features-dir "$FEATURES_DIR" \
    --output-dir "$GEN/$SUBSET" --device cuda --skip-existing

  echo "=== SIM $STEP: $(date) ==="
  # --generated-dir takes the PARENT of the subset dir, matching how
  # pipeline_train_eval.sh calls it ($EVAL_ROOT/generated, containing test-clean/).
  "$MOSS_PY" "$SIM_SCRIPT" \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_$SUBSET.jsonl.gz" \
    --audio-root "$AUDIO_ROOT" --generated-dir "$GEN" \
    --generated-suffix _resynthesized --max-seconds 0 \
    --embedder "$SIM_EMBEDDER" \
    --output-jsonl "$OUT/${SUBSET}_step$(printf '%08d' "$STEP")_sim${SIM_TAG}.jsonl" \
    --output-summary "$SUM" \
    --device cuda

  rm -rf "$GEN"
  echo "=== DONE $STEP: $(date) ==="
done

echo "sim_fine complete date=$(date)"
