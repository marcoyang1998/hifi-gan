#!/usr/bin/env bash
# Regenerate evaluation/generated/ wavs deleted by run/prune_generated_wavs.sh.
#
#   run/resynthesize_generated.sh <exp> [<exp> ...]   # named runs
#   run/resynthesize_generated.sh --from-log          # every run in pruned_generated.log
#
# Needs 2 GPUs and /genai/fsx-project. Submit it, do not run it bare:
#   sbatch -A genai_interns -q a100_genai_interns_high -p a100 --gres=gpu:a100:2 \
#          --cpus-per-task=16 --mem=128G --time=4:00:00 \
#          -o /storage/home/yangxiaoyu/experiments/_diskscan/resynth_%j.log \
#          run/resynthesize_generated.sh --from-log
#
# Measured cost: 2m36s per run (test-clean on GPU0, test-other on GPU1, in parallel),
# so ~3h for all 67 runs on one 2-GPU allocation. inference_spear.py --skip-existing
# makes this idempotent: re-running only fills in what is missing.
#
# This mirrors the synthesis stage of pipeline_train_eval.sh:157-168. It picks the
# highest-numbered g_ checkpoint, which is what eval used (VOCODER_CKPT=g_$MAX_STEPS)
# and what prune_discriminator_ckpts.sh guarantees is retained.

set -uo pipefail

EXPROOT=/storage/home/yangxiaoyu/experiments/hifi-gan
FEATROOT=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan
REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
ENCODER_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
LOG=/storage/home/yangxiaoyu/experiments/_diskscan/pruned_generated.log

if [[ ${1:-} == --from-log ]]; then
  [[ -f $LOG ]] || { echo "no $LOG" >&2; exit 1; }
  mapfile -t TARGETS < <(awk '{print $2}' "$LOG" | sort -u)
elif [[ $# -ge 1 ]]; then
  TARGETS=("$@")
else
  echo "usage: $0 <exp> [<exp> ...] | --from-log" >&2; exit 2
fi

[[ -d $FEATROOT ]] || { echo "ABORT: $FEATROOT not visible - need a compute node" >&2; exit 1; }
[[ -x $ENCODER_PY ]] || { echo "ABORT: $ENCODER_PY missing" >&2; exit 1; }

cd "$REPO" || exit 1
ok=0; bad=0

for exp in "${TARGETS[@]}"; do
  d=$EXPROOT/$exp
  ckpt=$(ls -1 "$d"/checkpoints/g_[0-9]* 2>/dev/null | sort | tail -1)

  if [[ -z $ckpt ]]; then
    echo "SKIP  $exp - no g_ checkpoint"; bad=$((bad+1)); continue
  fi
  if [[ ! -f $d/checkpoints/config.json ]]; then
    echo "SKIP  $exp - no checkpoints/config.json"; bad=$((bad+1)); continue
  fi
  for split in test-clean test-other; do
    [[ -d $FEATROOT/$exp/$split ]] || { echo "SKIP  $exp - fsx $split features missing"; bad=$((bad+1)); continue 2; }
  done

  echo "=== $exp  ($(basename "$ckpt"))  $(date -u +%H:%M:%S) ==="

  CUDA_VISIBLE_DEVICES=0 "$ENCODER_PY" inference_spear.py \
    --checkpoint-file "$ckpt" \
    --input-features-dir "$FEATROOT/$exp/test-clean" \
    --output-dir "$d/evaluation/generated/test-clean" --device cuda --skip-existing &
  pc=$!
  CUDA_VISIBLE_DEVICES=1 "$ENCODER_PY" inference_spear.py \
    --checkpoint-file "$ckpt" \
    --input-features-dir "$FEATROOT/$exp/test-other" \
    --output-dir "$d/evaluation/generated/test-other" --device cuda --skip-existing &
  po=$!
  wait "$pc"; rc_c=$?
  wait "$po"; rc_o=$?

  if (( rc_c == 0 && rc_o == 0 )); then
    n=$(find "$d/evaluation/generated" -type f -name '*.wav' 2>/dev/null | wc -l)
    echo "  ok - $n wavs"; ok=$((ok+1))
  else
    echo "  FAILED (test-clean rc=$rc_c, test-other rc=$rc_o)"; bad=$((bad+1))
  fi
done

echo
echo "======================================================================"
echo "resynthesised $ok run(s), $bad failed/skipped"
exit 0
