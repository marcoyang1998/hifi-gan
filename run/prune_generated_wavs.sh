#!/usr/bin/env bash
# Delete evaluation/generated/ resynthesized wavs from FINISHED, FULLY-SCORED HiFi-GAN runs.
#
#   run/prune_generated_wavs.sh                     # dry run over every experiment
#   run/prune_generated_wavs.sh --apply             # actually delete
#   run/prune_generated_wavs.sh [--apply] <exp>...  # restrict to named runs
#
# Must run where /genai/fsx-project is mounted (a compute node), because gate (5)
# verifies the fsx test features still exist. Wrap in srun/sbatch.
#
# WHY THIS EXISTS. evaluation/generated/ is ~180 GiB across 67 runs (~2.7 GiB each,
# 5559 wavs: test-clean 2620 + test-other 2939). It is the vocoder's output, and it
# is regenerable: measured at 2m36s per run on 2 A100s (test-clean and test-other
# synthesize in parallel, pipeline_train_eval.sh:157-168). All 67 runs is ~3 GPU-hours
# serial, ~45 min at 4 runs concurrent on one 8-GPU node. inference_spear.py takes
# --skip-existing, so a partial re-run resumes cleanly. Use run/resynthesize_generated.sh.
#
# The computed metrics are NOT here - every per-utterance score lives in
# evaluation/metrics/*.jsonl and is never touched by this script.
#
# WHAT IS DELIBERATELY NOT TOUCHED
#   - evaluation/metrics/. The entire published result; collect_results.py reads only this.
#   - evaluation/references/. Handled by prune_eval_scratch.sh, different lifecycle.
#   - evaluation/tools/. librispeech_spear_cb256/evaluation/tools is the single ViSQOL
#     build on this cluster; 66 other runs reach it by symlink. Never named here, and
#     gate (1)/(6) refuse symlinks so a stray link cannot be followed.
#   - _listen / _listen2. Hand-curated A/B sets with written analysis. They are
#     independent copies, NOT symlinks into generated/ (verified), and are ~21 MiB.
#
# THE DEPENDENCY THIS CREATES. After this runs, regenerating generated/ requires the
# fsx test-split features. Gate (5) proves per-run that they exist BEFORE deleting,
# rather than trusting a one-off audit. From this point on, prune_train_features.sh
# must keep dev-clean/test-clean/test-other - deleting those strands this 180 GiB.
#
# Deletion is restricted to the single literal relative path evaluation/generated.
# There is no wildcard that could widen, and the experiment dir is never removed.

set -uo pipefail

EXPROOT=/storage/home/yangxiaoyu/experiments/hifi-gan
FEATROOT=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan
LOG=/storage/home/yangxiaoyu/experiments/_diskscan/pruned_generated.log
TARGET=evaluation/generated
MIN_SUMMARIES=12

APPLY=0
if [[ ${1:-} == --apply ]]; then APPLY=1; shift; fi
if [[ $# -ge 1 ]]; then TARGETS=("$@"); else
  mapfile -t TARGETS < <(cd "$EXPROOT" && ls -d */ 2>/dev/null | tr -d /)
fi
if [[ ${1:-} == --apply ]]; then APPLY=1; shift; fi

(( APPLY )) && echo "*** APPLY MODE - deletions are real ***" || echo "=== DRY RUN (pass --apply to delete) ==="
echo "root=$EXPROOT"
echo "features=$FEATROOT"
echo

if [[ ! -d $FEATROOT ]]; then
  echo "ABORT: $FEATROOT not visible - run this on a compute node (srun/sbatch)." >&2
  exit 1
fi

ACTIVE=$(squeue -u "$USER" -h -o "%j" 2>/dev/null | tr '\n' ' ')

total=0; files=0; pruned=0; skipped=0

for exp in "${TARGETS[@]}"; do
  d=$EXPROOT/$exp; fail=""

  # (1) real directory, never a symlink
  if   [[ -L $d ]];   then fail="is a SYMLINK -> $(readlink "$d"); refusing"
  elif [[ ! -d $d ]]; then fail="no such experiment directory"
  fi

  # (2) training finished
  [[ -z $fail && ! -f $d/checkpoints/TRAINING_COMPLETE ]] \
    && fail="no TRAINING_COMPLETE - may still be training"

  # (3) fully scored. Deleting the audio for a half-scored run means resynthesising
  #     it to finish the score, which defeats the point.
  if [[ -z $fail ]]; then
    n=$(ls "$d"/evaluation/metrics/*_summary.json 2>/dev/null | wc -l)
    (( n >= MIN_SUMMARIES )) || fail="only $n metric summaries (<$MIN_SUMMARIES) - evaluation incomplete"
  fi

  # (4) no live job naming this run
  if [[ -z $fail ]]; then
    for j in $ACTIVE; do
      [[ -n $j && -f $d/logs/${j}_*.log ]] 2>/dev/null && fail="an active job ($j) references this run"
    done
  fi

  # (5) REGENERABILITY. The fsx test-split features are the input to resynthesis.
  #     Prove they exist for THIS run before deleting its audio.
  if [[ -z $fail ]]; then
    for split in test-clean test-other; do
      [[ -d $FEATROOT/$exp/$split ]] \
        || { fail="fsx features missing ($split) - NOT regenerable, keeping audio"; break; }
    done
  fi

  # (6) the vocoder checkpoint must still exist to resynthesise from
  if [[ -z $fail ]]; then
    ls "$d"/checkpoints/g_[0-9]* >/dev/null 2>&1 \
      || fail="no g_ checkpoint - NOT regenerable, keeping audio"
  fi

  if [[ -n $fail ]]; then
    printf "SKIP  %-58s %s\n" "${exp:0:58}" "$fail"; skipped=$((skipped+1)); continue
  fi

  t=$d/$TARGET
  # (7) never follow a symlink out of the experiment
  if [[ -L $t ]]; then
    printf "SKIP  %-58s %s is a SYMLINK -> %s\n" "${exp:0:58}" "$TARGET" "$(readlink "$t")"
    skipped=$((skipped+1)); continue
  fi
  [[ -d $t ]] || continue
  real=$(readlink -f "$t")
  if [[ $real != "$EXPROOT/$exp/"* ]]; then
    printf "SKIP  %-58s %s resolves outside the run (%s)\n" "${exp:0:58}" "$TARGET" "$real"
    skipped=$((skipped+1)); continue
  fi

  sz=$(du -s --block-size=1M "$t" 2>/dev/null | cut -f1)
  nf=$(find "$t" -type f 2>/dev/null | wc -l)
  (( sz > 0 )) || continue

  printf "%-5s %-58s %6d MiB in %6d files\n" \
    "$( ((APPLY)) && echo PRUNE || echo would )" "${exp:0:58}" "$sz" "$nf"

  if (( APPLY )); then
    rm -rf -- "$t"
    mkdir -p "$(dirname "$LOG")"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $exp freed=${sz}MiB files=$nf feat=$FEATROOT/$exp" >> "$LOG"
  fi
  total=$((total+sz)); files=$((files+nf)); pruned=$((pruned+1))
done

echo
echo "======================================================================"
printf "%s %d run(s), %d skipped\n" "$( ((APPLY)) && echo pruned || echo 'would prune' )" "$pruned" "$skipped"
printf "%s %d MiB (%.1f GiB) across %d files\n" \
  "$( ((APPLY)) && echo freed || echo 'would free' )" "$total" "$(echo "$total/1024" | bc -l)" "$files"
echo
echo "REGENERATE: run/resynthesize_generated.sh <exp> ...   (~2m36s per run on 2 A100s)"
echo "REMINDER:   the fsx test-split features are now load-bearing. prune_train_features.sh"
echo "            must only ever delete train-* splits."
exit 0
