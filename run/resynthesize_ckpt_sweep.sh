#!/usr/bin/env bash
# Regenerate ckpt_sweep/g_<step>/generated/ wavs deleted by run/prune_ckpt_sweep_wavs.sh.
#
#   run/resynthesize_ckpt_sweep.sh <exp>/<g_step> ...   # specific sweep points
#   run/resynthesize_ckpt_sweep.sh --from-log           # everything in pruned_ckpt_sweep.log
#
# Needs 2 GPUs and /genai/fsx-project. Submit it:
#   sbatch -A genai_interns -q a100_genai_interns_high -p a100 --gres=gpu:a100:2 \
#          --cpus-per-task=16 --mem=128G --time=4:00:00 \
#          -o /storage/home/yangxiaoyu/experiments/_diskscan/resynth_sweep_%j.log \
#          run/resynthesize_ckpt_sweep.sh --from-log
#
# ~2m36s per sweep point (test-clean on GPU0, test-other on GPU1). Mirrors the
# synthesis stage of run/sbatch_ckpt_sweep.sh:88-101. --skip-existing makes it
# idempotent. This only re-synthesises; it does NOT re-score, because metrics/
# was never deleted.

set -uo pipefail

EXPROOT=/storage/home/yangxiaoyu/experiments/hifi-gan
FEATROOT=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan
REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
ENCODER_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
LOG=/storage/home/yangxiaoyu/experiments/_diskscan/pruned_ckpt_sweep.log

if [[ ${1:-} == --from-log ]]; then
  [[ -f $LOG ]] || { echo "no $LOG" >&2; exit 1; }
  mapfile -t TARGETS < <(awk '{print $2}' "$LOG" | sort -u)
elif [[ $# -ge 1 ]]; then
  TARGETS=("$@")
else
  echo "usage: $0 <exp>/<g_step> ... | --from-log" >&2; exit 2
fi

[[ -d $FEATROOT ]]  || { echo "ABORT: $FEATROOT not visible - need a compute node" >&2; exit 1; }
[[ -x $ENCODER_PY ]] || { echo "ABORT: $ENCODER_PY missing" >&2; exit 1; }

cd "$REPO" || exit 1
ok=0; bad=0

for spec in "${TARGETS[@]}"; do
  exp=${spec%%/*}; step=${spec##*/}
  d=$EXPROOT/$exp
  ckpt=$d/checkpoints/$step
  out=$d/ckpt_sweep/$step

  if [[ ! -f $ckpt ]]; then echo "SKIP  $spec - no checkpoints/$step"; bad=$((bad+1)); continue; fi
  if [[ ! -f $d/checkpoints/config.json ]]; then echo "SKIP  $spec - no config.json"; bad=$((bad+1)); continue; fi
  for s in test-clean test-other; do
    [[ -d $FEATROOT/$exp/$s ]] || { echo "SKIP  $spec - fsx $s features missing"; bad=$((bad+1)); continue 2; }
  done

  echo "=== $spec  $(date -u +%H:%M:%S) ==="
  mkdir -p "$out/generated"

  CUDA_VISIBLE_DEVICES=0 "$ENCODER_PY" inference_spear.py \
    --checkpoint-file "$ckpt" \
    --input-features-dir "$FEATROOT/$exp/test-clean" \
    --output-dir "$out/generated/test-clean" --device cuda --skip-existing &
  p1=$!
  CUDA_VISIBLE_DEVICES=1 "$ENCODER_PY" inference_spear.py \
    --checkpoint-file "$ckpt" \
    --input-features-dir "$FEATROOT/$exp/test-other" \
    --output-dir "$out/generated/test-other" --device cuda --skip-existing &
  p2=$!
  # Reap individually -- a bare `wait` reports only the last child.
  synth_ok=1
  for p in $p1 $p2; do wait "$p" || synth_ok=0; done

  if (( synth_ok )); then
    n=$(find "$out/generated" -type f -name '*.wav' 2>/dev/null | wc -l)
    echo "  ok - $n wavs"; ok=$((ok+1))
  else
    echo "  FAILED"; bad=$((bad+1))
  fi
done

echo
echo "======================================================================"
echo "resynthesised $ok sweep point(s), $bad failed/skipped"
exit 0
