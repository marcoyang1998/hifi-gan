#!/usr/bin/env bash
# Delete the TRAIN splits of finished HiFi-GAN feature trees, keeping dev/test.
#
#   run/prune_train_features.sh <exp> [<exp> ...]            # dry run, prints what it would free
#   run/prune_train_features.sh --apply <exp> [<exp> ...]    # actually delete
#
# Must run where /genai/fsx-project is mounted (a compute node), so wrap it in sbatch/srun.
#
# WHY THIS EXISTS. Each 512-d feature tree is ~174 GiB, of which train-clean-100 + train-clean-360 +
# train-other-500 are 97.8%. Once an experiment has trained and been evaluated, the train splits are
# dead weight: everything needed to re-synthesise or re-score lives in dev-clean/test-clean/
# test-other. Re-extraction costs ~10 min on 8 GPUs, so this is reversible - PROVIDED the source
# encoder checkpoint still exists, which is what check (4) below enforces per experiment rather
# than trusting a one-off audit.
#
# THE FAILURE MODE THIS IS BUILT AROUND. Two entries under $ROOT are SYMLINKS into a third:
#     librispeech_salmonn2_cb256_recon_lam05_inputnorm   -> ..._recon_lam05
#     librispeech_salmonn2_cb256_recon_lam05_noiseaug_ft -> ..._recon_lam05
# `rm -rf <symlink>/train-*` resolves through the link and would delete the train features of
# lam05, which is the base for the TTS and robustness work and is explicitly being KEPT. Check (1)
# refuses any symlinked argument. The guard lives here, not in the caller's memory.
#
# Deletion is restricted to the three literal train-* directory names. There is no wildcard that
# could widen, and the parent tree is never itself removed.
#
# THE SECOND FAILURE MODE, learned the hard way on 2026-09-18. Checks (1)-(5) all ask about the
# experiment being NAMED. None of them asked whether some OTHER arm was reading this tree right
# now. Sharing is the norm here, so "finished and fully evaluated" does not imply "unused":
# ..._resid_b05 passed every check while librispeech_s2residb05big_cos200k was 172300 steps into a
# 200000-step run against it, and the prune killed that run. Check (6) closes it.

set -uo pipefail

ROOT=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan
# Experiment dirs are split across two roots: older arms under home, the 361m/06b arms on fsx.
# Override with EXPROOT=... when pruning an arm whose experiment dir is not the home one; the
# checks below (TRAINING_COMPLETE, metric summaries, extract logs) all read from here.
EXPROOT=${EXPROOT:-/storage/home/yangxiaoyu/experiments/hifi-gan}
REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
LOG=/storage/home/yangxiaoyu/experiments/_diskscan/pruned.log
TRAIN_SPLITS=(train-clean-100 train-clean-360 train-other-500)
KEEP_REQUIRED=(dev-clean test-clean test-other)
# Both experiment roots, for check (6): a tree's dependents may live in either,
# independently of which one $EXPROOT points the NAMED experiment at.
ALL_EXPROOTS=(/storage/home/yangxiaoyu/experiments/hifi-gan
              /genai/fsx-project/yangxiaoyu/experiments/hifi-gan)
# A dependent that wrote a checkpoint this recently is treated as live.
LIVE_WINDOW=${LIVE_WINDOW:-3600}

APPLY=0
if [[ ${1:-} == --apply ]]; then APPLY=1; shift; fi
[[ $# -ge 1 ]] || { echo "usage: $0 [--apply] <exp> [<exp> ...]" >&2; exit 2; }

(( APPLY )) && echo "*** APPLY MODE - deletions are real ***" || echo "=== DRY RUN (pass --apply to delete) ==="
echo "root=$ROOT"
echo

# encoder_ckpt_for <exp> -> prints the checkpoint path, or nothing if it cannot be determined.
# Two provenance sources: the per-experiment extract script (older runs) and the "encoder=" line
# that pipeline_extract.sh started echoing. Both are expanded against ENCODER_REPO because the
# scripts store it as $ENCODER_REPO/...
encoder_ckpt_for() {
  local exp=$1 ck="" ENCODER_REPO=/storage/home/yangxiaoyu/workspace/unified_encoder
  local script=$REPO/run/${exp}_extract.sh
  if [[ -f $script ]]; then
    ck=$(grep -oP '^ENCODER_CKPT=\K\S+' "$script" | tr -d '"' | head -1)
    ck=${ck//\$ENCODER_REPO/$ENCODER_REPO}
    ck=${ck//\$\{ENCODER_REPO\}/$ENCODER_REPO}
  fi
  if [[ -z $ck ]]; then
    # Not anchored to start-of-line: the 95m-era extract logs emit "frontend=spear encoder=..."
    # on a single line, while the 361m ones put encoder= first. Both must parse.
    ck=$(grep -ohP '(^|\s)encoder=\K\S+' "$EXPROOT/$exp"/logs/*extract*.log 2>/dev/null | head -1)
  fi
  echo "$ck"
}

total_mib=0; total_files=0; pruned=0; skipped=0

for exp in "$@"; do
  echo "--- $exp"
  d=$ROOT/$exp
  fail=""

  # (1) real directory under ROOT, never a symlink - see header
  if [[ -L $d ]]; then
    fail="is a SYMLINK -> $(readlink "$d"); refusing (would delete the target's train data)"
  elif [[ ! -d $d ]]; then
    fail="no such feature directory"
  else
    real=$(readlink -f "$d")
    [[ $real == "$ROOT"/* ]] || fail="resolves outside \$ROOT: $real"
  fi

  # (2) training finished
  [[ -z $fail && ! -f $EXPROOT/$exp/checkpoints/TRAINING_COMPLETE ]] \
    && fail="no TRAINING_COMPLETE marker - experiment may still be running"

  # (3) fully evaluated
  if [[ -z $fail ]]; then
    n=$(ls "$EXPROOT/$exp"/evaluation/metrics/*_summary.json 2>/dev/null | wc -l)
    (( n >= 12 )) || fail="only $n metric summaries (<12) - evaluation incomplete"
  fi

  # (4) reversibility: the encoder that produced this tree must still exist
  ck=""
  if [[ -z $fail ]]; then
    ck=$(encoder_ckpt_for "$exp")
    if [[ -z $ck ]]; then
      # fbank trees have no encoder at all; they are pure CPU lhotse features
      if [[ $exp == librispeech_fbank* ]]; then ck="(none - lhotse Fbank, no checkpoint needed)"
      else fail="cannot determine source encoder checkpoint - provenance unknown"; fi
    # -e, not -f: FRONTEND=wavlm arms record a model DIRECTORY as their encoder, not a .pt
    # file. Same distinction submit_pipeline.sh:47 already makes for this argument.
    elif [[ ! -e $ck ]]; then
      fail="encoder checkpoint MISSING ($ck) - deletion would be irreversible"
    fi
  fi

  # (5) eval splits must still be there
  if [[ -z $fail ]]; then
    for k in "${KEEP_REQUIRED[@]}"; do
      [[ -d $d/$k ]] || { fail="missing $k - tree already partially pruned, not touching it"; break; }
    done
  fi

  # (6) NOTHING ELSE IS STILL TRAINING THROUGH THIS TREE.
  #
  # Added 2026-09-18, the morning after this cost 24 GPU-hours. Check (1)
  # refuses a symlinked ARGUMENT, but says nothing about the reverse direction:
  # other arms symlinking INTO the tree being pruned. Feature trees are shared
  # on purpose -- an arm that changes only the vocoder points at an existing
  # tree so the two are byte-identical on their input -- so a finished
  # experiment's train splits can still be the live input of a running one.
  #
  # That is exactly what happened. librispeech_salmonn2_cb256_recon_lam05_pclean01_resid_b05
  # was complete and fully evaluated, so checks (1)-(5) all passed, and
  # librispeech_s2residb05big_cos200k was 172300 steps into a 200000-step run
  # reading through a symlink at it. The prune killed it with a
  # FileNotFoundError out of a DataLoader worker.
  #
  # Two shapes of dependency, both real in $ROOT today: the whole arm dir is a
  # symlink (librispeech_s2residb05big_cont50k -> ..._resid_b05), or the arm dir
  # is real and its individual SPLITS are symlinks
  # (librispeech_salmonn2_361m_lhgigavox_mvq01_big/train-clean-100 ->
  # ../librispeech_salmonn2_361m_lhgigavox_mvq01/train-clean-100).
  #
  # AND THEY CHAIN. The live 361M run reads
  # librispeech_361mlhgvmvq01big_cos200k -> ..._mvq01_big, whose splits then
  # point at ..._mvq01 -- two hops, so a one-hop test declares ..._mvq01 free to
  # prune while a job is reading it. The first version of this check did exactly
  # that. Resolve the SPLIT PATH end to end instead of casing on the shape:
  # readlink -m collapses the whole chain and needs nothing to exist, so it is
  # correct at any depth and on an already-pruned tree.
  #
  # A dependent is "still training" if it has a checkpoints dir but no
  # TRAINING_COMPLETE, or if its newest checkpoint was written within
  # $LIVE_WINDOW seconds. The second test catches a run that has not reached
  # --max_steps yet; the first catches one that died and will be resumed.
  # Experiment dirs are split across two roots, so both are searched regardless
  # of $EXPROOT (which scopes the NAMED experiment only).
  if [[ -z $fail ]]; then
    now=$(date +%s)
    for other in "$ROOT"/*; do
      name=$(basename "$other")
      [[ $name == "$exp" ]] && continue
      dep=0
      for s in "${TRAIN_SPLITS[@]}"; do
        [[ $(readlink -m "$other/$s") == "$(readlink -m "$real/$s")" ]] && { dep=1; break; }
      done
      (( dep )) || continue
      for r in "${ALL_EXPROOTS[@]}"; do
        cpdir=$r/$name/checkpoints
        [[ -d $cpdir ]] || continue
        if [[ ! -f $cpdir/TRAINING_COMPLETE ]]; then
          fail="$name reads this tree and has no TRAINING_COMPLETE ($cpdir) - mid-run or awaiting resume"
          break
        fi
        newest=$(ls -t "$cpdir"/do_* 2>/dev/null | head -1)
        if [[ -n $newest ]] && (( now - $(stat -c %Y "$newest") < LIVE_WINDOW )); then
          fail="$name reads this tree and wrote $(basename "$newest") $(( (now - $(stat -c %Y "$newest")) / 60 ))m ago - still active"
          break
        fi
      done
      [[ -n $fail ]] && break
    done
  fi

  if [[ -n $fail ]]; then
    echo "    SKIP: $fail"
    skipped=$((skipped+1)); echo; continue
  fi

  echo "    encoder: $ck"
  exp_mib=0; exp_files=0
  for s in "${TRAIN_SPLITS[@]}"; do
    [[ -d $d/$s ]] || { echo "    $s: already absent"; continue; }
    mib=$(du -s --block-size=1M "$d/$s" 2>/dev/null | cut -f1)
    nf=$(find "$d/$s" -type f 2>/dev/null | wc -l)
    exp_mib=$((exp_mib+mib)); exp_files=$((exp_files+nf))
    if (( APPLY )); then
      rm -rf -- "$d/$s"
      [[ -e $d/$s ]] && { echo "    $s: DELETE FAILED"; continue; }
      echo "    $s: deleted ${mib} MiB / ${nf} files"
    else
      echo "    $s: would delete ${mib} MiB / ${nf} files"
    fi
  done

  if (( APPLY )); then
    # Self-documenting recovery note, so restoring never needs archaeology.
    cat > "$d/RESTORE.md" <<EOF
# Train splits pruned

Removed $(date -u +%Y-%m-%dT%H:%M:%SZ): train-clean-100, train-clean-360, train-other-500
(${exp_mib} MiB, ${exp_files} files). dev-clean, dev-other, test-clean and test-other were kept, so
evaluation and re-synthesis still work unchanged; only re-TRAINING needs these back.

Source encoder: $ck

Restore by re-running the extract stage, which rewrites the train splits in place:

    cd $REPO
    ./run/submit_pipeline.sh $exp $ck extract

If this experiment needs a non-default frontend, encoder architecture or a bottleneck head, pass the
same FRONTEND / ENCODER_ARCH / BOTTLENECK_DIM it was originally extracted with (see
run/${exp}_extract.sh or the encoder= line in $EXPROOT/$exp/logs/*extract*.log). FRONTEND=wavlm arms
also need EXP_ROOT_BASE=$EXPROOT, and their encoder is a model directory rather than a .pt file.
EOF
    mkdir -p "$(dirname "$LOG")"
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $exp ${exp_mib}MiB ${exp_files}files ckpt=$ck" >> "$LOG"
  fi

  total_mib=$((total_mib+exp_mib)); total_files=$((total_files+exp_files)); pruned=$((pruned+1))
  echo
done

echo "======================================================================"
printf "%s %d experiment(s), %d skipped\n" "$( ((APPLY)) && echo pruned || echo 'would prune' )" "$pruned" "$skipped"
printf "%s %d MiB (%.1f GiB) across %d files\n" \
  "$( ((APPLY)) && echo freed || echo 'would free' )" "$total_mib" "$(echo "$total_mib/1024" | bc -l)" "$total_files"
(( skipped > 0 )) && echo "NOTE: $skipped experiment(s) were skipped - see reasons above"
exit 0
