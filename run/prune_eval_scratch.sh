#!/usr/bin/env bash
# Delete regenerable evaluation scratch from FINISHED HiFi-GAN runs.
#
#   run/prune_eval_scratch.sh                        # dry run over every experiment
#   run/prune_eval_scratch.sh --apply                # actually delete
#   run/prune_eval_scratch.sh [--apply] <exp> ...    # restrict to named runs
#   run/prune_eval_scratch.sh --only preflight       # one target instead of both
#
# Must run where the experiment tree is writable; unlike the feature pruner this touches only
# /storage/home, so it does not need /genai/fsx-project and will run anywhere.
#
# WHY THIS EXISTS. The two largest items under $EXPROOT are not checkpoints:
#
#   evaluation/references/   ~138 GB   PCM16 *_reference.wav + *_degraded16.wav slices written
#                                      on demand by evaluate_pesq.py. Rebuilt automatically and
#                                      for free from the original LibriSpeech audio the next
#                                      time PESQ/ViSQOL runs. The computed *_summary.json files
#                                      are what carry the results and are never touched here.
#   preflight/               ~54 GB    the 100-cut smoke gate written by pipeline_smoke.sh
#                                      ($EXP_ROOT/preflight/{features,checkpoints,generated}).
#                                      Nothing reads it once the gate has passed and
#                                      collect_results.py never looks at it.
#
# WHAT IS DELIBERATELY NOT TOUCHED
#   - evaluation/generated/. It looks equally regenerable, but backfill_stoi.sh and
#     backfill_sim.sh exist specifically to add a metric WITHOUT resynthesis and read these
#     wavs to do it ("their generated + original audio is all retained"), and the _listen /
#     _listen2 review dirs point into this tree.
#   - evaluation/tools/. librispeech_spear_cb256/evaluation/tools is the single ViSQOL build
#     on this cluster; every other experiment reaches it through a symlink (VISQOL_SRC in
#     run/pipeline_common.sh). Deleting it breaks ViSQOL everywhere. This script never names
#     it, and check (5) refuses symlinked targets so a stray link can't be followed either.
#   - evaluation/metrics/ and checkpoints/logs/. These are the only inputs collect_results.py
#     reads, i.e. the entire published result. Tiny, and never candidates.
#
# Deletion is restricted to the two literal relative paths in TARGET_DIRS. There is no wildcard
# that could widen, and the experiment directory is never itself removed.

set -uo pipefail

EXPROOT=/storage/home/yangxiaoyu/experiments/hifi-gan
LOG=/storage/home/yangxiaoyu/experiments/_diskscan/pruned_eval_scratch.log

TARGET_DIRS=(preflight evaluation/references)

APPLY=0
if [[ ${1:-} == --apply ]]; then APPLY=1; shift; fi
if [[ ${1:-} == --only ]]; then
  case ${2:-} in
    preflight)  TARGET_DIRS=(preflight) ;;
    references) TARGET_DIRS=(evaluation/references) ;;
    *) echo "usage: $0 [--apply] [--only preflight|references] [<exp> ...]" >&2; exit 2 ;;
  esac
  shift 2
fi
if [[ ${1:-} == --apply ]]; then APPLY=1; shift; fi

if [[ $# -ge 1 ]]; then TARGETS=("$@"); else
  mapfile -t TARGETS < <(cd "$EXPROOT" && ls -d */ 2>/dev/null | tr -d /)
fi

(( APPLY )) && echo "*** APPLY MODE - deletions are real ***" || echo "=== DRY RUN (pass --apply to delete) ==="
echo "root=$EXPROOT"
echo "targets=${TARGET_DIRS[*]}"
echo

# A run with a live SLURM job must not be touched: pipeline_train_eval.sh writes into
# evaluation/ while it runs, and pipeline_smoke.sh writes into preflight/.
ACTIVE=$(squeue -u "$USER" -h -o "%j" 2>/dev/null | tr '\n' ' ')

total=0; files=0; pruned=0; skipped=0

for exp in "${TARGETS[@]}"; do
  d=$EXPROOT/$exp; fail=""

  # (1) real directory, never a symlink - we must not delete through a link into another tree
  if   [[ -L $d ]];   then fail="is a SYMLINK -> $(readlink "$d"); refusing"
  elif [[ ! -d $d ]]; then fail="no such experiment directory"
  fi

  # (2) training finished
  [[ -z $fail && ! -f $d/checkpoints/TRAINING_COMPLETE ]] \
    && fail="no TRAINING_COMPLETE - may still be training"

  # (3) fully evaluated. A half-scored run keeps its references, because finishing the score
  #     without them means regenerating them anyway.
  if [[ -z $fail ]]; then
    n=$(ls "$d"/evaluation/metrics/*_summary.json 2>/dev/null | wc -l)
    (( n >= 12 )) || fail="only $n metric summaries (<12) - evaluation incomplete"
  fi

  # (4) no live job naming this run
  if [[ -z $fail ]]; then
    for j in $ACTIVE; do
      [[ -n $j && -f $d/logs/${j}_*.log ]] 2>/dev/null && fail="an active job ($j) references this run"
    done
  fi

  if [[ -n $fail ]]; then
    printf "SKIP  %-58s %s\n" "${exp:0:58}" "$fail"; skipped=$((skipped+1)); continue
  fi

  esz=0; ecnt=0; parts=""
  for rel in "${TARGET_DIRS[@]}"; do
    t=$d/$rel
    # (5) never follow a symlink out of the experiment - this is what keeps the shared
    #     ViSQOL build safe if anything ever links evaluation/references elsewhere.
    if [[ -L $t ]]; then
      printf "      %-56s %s is a SYMLINK -> %s; skipping\n" "" "$rel" "$(readlink "$t")"; continue
    fi
    [[ -d $t ]] || continue
    real=$(readlink -f "$t")
    if [[ $real != "$EXPROOT/$exp/"* ]]; then
      printf "      %-56s %s resolves outside the run (%s); skipping\n" "" "$rel" "$real"; continue
    fi

    sz=$(du -s --block-size=1M "$t" 2>/dev/null | cut -f1)
    nf=$(find "$t" -type f 2>/dev/null | wc -l)
    (( sz > 0 )) || continue
    esz=$((esz+sz)); ecnt=$((ecnt+nf)); parts="$parts $rel(${sz}M)"
    (( APPLY )) && rm -rf -- "$t"
  done

  if (( esz == 0 )); then
    printf "ok    %-58s nothing to remove\n" "${exp:0:58}"; continue
  fi

  printf "%-5s %-58s %6d MiB in %7d files -%s\n" \
    "$( ((APPLY)) && echo PRUNE || echo would )" "${exp:0:58}" "$esz" "$ecnt" "$parts"

  if (( APPLY )); then
    mkdir -p "$(dirname "$LOG")"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $exp freed=${esz}MiB files=$ecnt dirs=$parts" >> "$LOG"
  fi
  total=$((total+esz)); files=$((files+ecnt)); pruned=$((pruned+1))
done

echo
echo "======================================================================"
printf "%s %d run(s), %d skipped\n" "$( ((APPLY)) && echo pruned || echo 'would prune' )" "$pruned" "$skipped"
printf "%s %d MiB (%.1f GiB) across %d files\n" \
  "$( ((APPLY)) && echo freed || echo 'would free' )" "$total" "$(echo "$total/1024" | bc -l)" "$files"
echo
echo "references are rebuilt by the next PESQ/ViSQOL run; preflight is not rebuilt and is not read."
exit 0
