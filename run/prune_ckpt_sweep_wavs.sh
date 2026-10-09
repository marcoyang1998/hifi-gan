#!/usr/bin/env bash
# Delete ckpt_sweep/g_<step>/generated/ wavs from HiFi-GAN runs, keeping metrics/.
#
#   run/prune_ckpt_sweep_wavs.sh                     # dry run over every experiment
#   run/prune_ckpt_sweep_wavs.sh --apply             # actually delete
#   run/prune_ckpt_sweep_wavs.sh [--apply] <exp>...  # restrict to named runs
#
# Touches only /storage/home, so it runs anywhere; no /genai/fsx-project needed.
#
# WHY. sbatch_ckpt_sweep.sh re-scores an already-trained vocoder at non-final
# generator checkpoints, writing $EXP_ROOT/ckpt_sweep/g_<step>/{generated,metrics}.
# Each sweep point is a full 5559-wav synthesis (~2.7 GiB); 9 runs x 43 points is
# ~116 GiB. The audio is pure intermediate: every consumer of the sweep
# (tools/collect_capacity_table.py, encoder_scaling_table.py,
# encoder_scaling_capacity.py, encoder_scaling_sim_best.py) reads only metrics/.
# Verified by grep: none of them reference .wav or generated/.
#
# Regenerating one point is ~2m36s on 2 A100s and needs no training and no feature
# extraction - see run/resynthesize_ckpt_sweep.sh.
#
# WHAT IS DELIBERATELY NOT TOUCHED
#   - ckpt_sweep/g_<step>/metrics/. This IS the sweep result. A few MiB per point.
#     Includes the *.sharedref backups from the pre-fix_visqol scoring pass; those
#     are JSON score records that merely cite wav paths, so they stay valid.
#   - evaluation/. Different lifecycle, handled by prune_generated_wavs.sh. Note the
#     sweep reads evaluation/references/ READ-ONLY when it runs, so re-running a
#     sweep needs references present (they rebuild free on the next PESQ/ViSQOL pass).
#   - checkpoints/. Gate (2) requires the source g_ to survive; it is what makes
#     this reversible. Do not combine this with a g_ prune.
#
# Deletion matches only the literal path ckpt_sweep/g_<digits>/generated.

set -uo pipefail

EXPROOT=/storage/home/yangxiaoyu/experiments/hifi-gan
LOG=/storage/home/yangxiaoyu/experiments/_diskscan/pruned_ckpt_sweep.log

APPLY=0
if [[ ${1:-} == --apply ]]; then APPLY=1; shift; fi
if [[ $# -ge 1 ]]; then TARGETS=("$@"); else
  mapfile -t TARGETS < <(cd "$EXPROOT" && ls -d */ 2>/dev/null | tr -d /)
fi
if [[ ${1:-} == --apply ]]; then APPLY=1; shift; fi

(( APPLY )) && echo "*** APPLY MODE - deletions are real ***" || echo "=== DRY RUN (pass --apply to delete) ==="
echo "root=$EXPROOT"
echo

ACTIVE=$(squeue -u "$USER" -h -o "%j" 2>/dev/null | tr '\n' ' ')

total=0; files=0; pruned=0; skipped=0; runs=0

for exp in "${TARGETS[@]}"; do
  d=$EXPROOT/$exp
  [[ -d $d/ckpt_sweep ]] || continue
  runs=$((runs+1))

  # (1) run dir and sweep dir must be real, not symlinks
  if [[ -L $d || -L $d/ckpt_sweep ]]; then
    printf "SKIP  %-56s %s\n" "${exp:0:56}" "run or ckpt_sweep is a SYMLINK; refusing"
    skipped=$((skipped+1)); continue
  fi

  # (4) no live job naming this run
  jobfail=""
  for j in $ACTIVE; do
    [[ -n $j && -f $d/logs/${j}_*.log ]] 2>/dev/null && jobfail="an active job ($j) references this run"
  done
  if [[ -n $jobfail ]]; then
    printf "SKIP  %-56s %s\n" "${exp:0:56}" "$jobfail"
    skipped=$((skipped+1)); continue
  fi

  for p in "$d"/ckpt_sweep/g_[0-9]*; do
    [[ -d $p ]] || continue
    step=$(basename "$p")
    g=$p/generated
    fail=""

    # (2) reversibility: the source generator checkpoint must still exist
    [[ -f $d/checkpoints/$step ]] || fail="source checkpoints/$step missing - NOT regenerable"

    # (3) the point must actually have been scored; otherwise the audio is still needed
    if [[ -z $fail ]]; then
      n=$(ls "$p"/metrics/*summary*.json 2>/dev/null | wc -l)
      (( n > 0 )) || fail="no metric summaries - sweep point not scored yet"
    fi

    # (5) never follow a symlink out of the run
    if [[ -z $fail && -L $g ]]; then
      fail="generated/ is a SYMLINK -> $(readlink "$g")"
    fi
    if [[ -z $fail && -d $g ]]; then
      real=$(readlink -f "$g")
      [[ $real == "$d/ckpt_sweep/$step/"* ]] || fail="generated/ resolves outside the sweep point ($real)"
    fi

    if [[ -n $fail ]]; then
      printf "SKIP  %-40s %-12s %s\n" "${exp:0:40}" "$step" "$fail"
      skipped=$((skipped+1)); continue
    fi
    [[ -d $g ]] || continue

    sz=$(du -s --block-size=1M "$g" 2>/dev/null | cut -f1)
    nf=$(find "$g" -type f 2>/dev/null | wc -l)
    (( sz > 0 )) || continue

    printf "%-5s %-40s %-12s %6d MiB in %5d files\n" \
      "$( ((APPLY)) && echo PRUNE || echo would )" "${exp:0:40}" "$step" "$sz" "$nf"

    if (( APPLY )); then
      rm -rf -- "$g"
      if [[ -e $g ]]; then echo "    DELETE FAILED"; continue; fi
      mkdir -p "$(dirname "$LOG")"
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $exp/$step freed=${sz}MiB files=$nf" >> "$LOG"
    fi
    total=$((total+sz)); files=$((files+nf)); pruned=$((pruned+1))
  done
done

echo
echo "======================================================================"
printf "%s %d sweep point(s) across %d run(s), %d skipped\n" \
  "$( ((APPLY)) && echo pruned || echo 'would prune' )" "$pruned" "$runs" "$skipped"
printf "%s %d MiB (%.1f GiB) across %d files\n" \
  "$( ((APPLY)) && echo freed || echo 'would free' )" "$total" "$(echo "$total/1024" | bc -l)" "$files"
echo
echo "metrics/ kept on every point. REGENERATE: run/resynthesize_ckpt_sweep.sh"
exit 0
