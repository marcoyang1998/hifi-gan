#!/usr/bin/env bash
# Delete non-final do_ (discriminator + optimizer) checkpoints from FINISHED HiFi-GAN runs.
#
#   run/prune_discriminator_ckpts.sh            # dry run over every experiment
#   run/prune_discriminator_ckpts.sh --apply    # actually delete
#   run/prune_discriminator_ckpts.sh [--apply] <exp> [<exp> ...]   # restrict to named runs
#
# WHY. A do_ file is ~928 MiB against ~59 MiB for the paired g_ generator, and it is read ONLY
# to resume training (scan_paired_checkpoints). Synthesis and every metric use g_$MAX_STEPS -
# see VOCODER_CKPT in pipeline_train_eval.sh. With --keep_last_k 5 and --milestone_interval
# 50000 a finished 200k run accumulates 8 do_ files = ~7.4 GiB, of which 7 are dead weight.
#
# This is finishing an existing convention, not inventing one: 27 of 41 experiments already
# keep exactly one do_. Only the recent 14 still carry all 8.
#
# WHAT IS DELIBERATELY KEPT
#   - every g_ file. They are cheap (18.5 GiB for all 41 runs) and they are the ONLY way to
#     evaluate a step other than the last. That matters here because eval hardcodes the FINAL
#     checkpoint while runs are often ranked by their BEST validation mel, which for several
#     runs is a different step (dual_b07_uni @195k, resid_b01 @140k, bn128_nomvq @145k).
#   - the highest-numbered do_. It is the sole resume point, so keeping it preserves the option
#     of extending a run - dual_b07_beta and bn128_nomvq were both still improving at 200k.
#
# Deletion is restricted to files matching do_<digits> that are NOT the highest step present.
# The parent directory is never removed and g_* is never matched.

set -uo pipefail

EXPROOT=/storage/home/yangxiaoyu/experiments/hifi-gan
LOG=/storage/home/yangxiaoyu/experiments/_diskscan/pruned_discriminators.log

APPLY=0
if [[ ${1:-} == --apply ]]; then APPLY=1; shift; fi

if [[ $# -ge 1 ]]; then TARGETS=("$@"); else
  mapfile -t TARGETS < <(cd "$EXPROOT" && ls -d */ 2>/dev/null | tr -d /)
fi

(( APPLY )) && echo "*** APPLY MODE - deletions are real ***" || echo "=== DRY RUN (pass --apply to delete) ==="
echo "root=$EXPROOT"; echo

# Runs with an active SLURM job must not be touched: a live trainer writes do_ files and
# scan_paired_checkpoints would resume from a pair we deleted underneath it.
ACTIVE=$(squeue -u "$USER" -h -o "%j" 2>/dev/null | tr '\n' ' ')

total=0; files=0; pruned=0; skipped=0

for exp in "${TARGETS[@]}"; do
  d=$EXPROOT/$exp; c=$d/checkpoints; fail=""

  if   [[ -L $d ]];   then fail="is a SYMLINK -> $(readlink "$d"); refusing"
  elif [[ ! -d $c ]]; then fail="no checkpoints directory"
  fi

  [[ -z $fail && ! -f $c/TRAINING_COMPLETE ]] && fail="no TRAINING_COMPLETE - may still be training"

  if [[ -z $fail ]]; then
    n=$(ls "$d"/evaluation/metrics/*_summary.json 2>/dev/null | wc -l)
    (( n >= 12 )) || fail="only $n metric summaries (<12) - evaluation incomplete"
  fi

  # Cheap name-based liveness check; TRAINING_COMPLETE above is the real guard.
  if [[ -z $fail ]]; then
    for j in $ACTIVE; do
      [[ $j == *train_eval* ]] && grep -q . <<<"$j" && [[ -f $c/../logs/${j}_*.log ]] 2>/dev/null \
        && fail="an active job ($j) references this run"
    done
  fi

  if [[ -n $fail ]]; then
    printf "SKIP  %-58s %s\n" "${exp:0:58}" "$fail"; skipped=$((skipped+1)); continue
  fi

  mapfile -t dos < <(find "$c" -maxdepth 1 -type f -regex '.*/do_[0-9]+' -printf '%f\n' | sort)
  if (( ${#dos[@]} <= 1 )); then
    printf "ok    %-58s already at %d do_ file(s)\n" "${exp:0:58}" "${#dos[@]}"; continue
  fi

  keep=${dos[-1]}
  # The retained do_ must pair with a real g_, otherwise the run becomes unresumable silently.
  if [[ ! -f $c/g_${keep#do_} ]]; then
    printf "SKIP  %-58s %s has no paired g_; refusing\n" "${exp:0:58}" "$keep"; skipped=$((skipped+1)); continue
  fi

  esz=0; ecnt=0
  for f in "${dos[@]::${#dos[@]}-1}"; do
    sz=$(( $(stat -c %s "$c/$f") / 1048576 ))
    esz=$((esz+sz)); ecnt=$((ecnt+1))
    (( APPLY )) && rm -f -- "$c/$f"
  done
  printf "%-5s %-58s %5d MiB in %d files (kept %s)\n" \
    "$( ((APPLY)) && echo PRUNE || echo would )" "${exp:0:58}" "$esz" "$ecnt" "$keep"

  if (( APPLY )); then
    mkdir -p "$(dirname "$LOG")"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $exp freed=${esz}MiB files=$ecnt kept=$keep" >> "$LOG"
  fi
  total=$((total+esz)); files=$((files+ecnt)); pruned=$((pruned+1))
done

echo
echo "======================================================================"
printf "%s %d run(s), %d skipped\n" "$( ((APPLY)) && echo pruned || echo 'would prune' )" "$pruned" "$skipped"
printf "%s %d MiB (%.1f GiB) across %d files\n" \
  "$( ((APPLY)) && echo freed || echo 'would free' )" "$total" "$(echo "$total/1024" | bc -l)" "$files"
exit 0
