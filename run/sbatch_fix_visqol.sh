#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_shared
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH -J hfg_fix_visqol
#SBATCH -o /home/yangxiaoyu/workspace/unified_encoder/logs/%x_%j.log
#
# Repair ViSQOL for ckpt_sweep points scored with a SHARED reference dir.
#
# THE BUG. evaluate_pesq.py writes the 16-bit *_degraded16.wav copy of the
# GENERATED audio next to the reference wav, guarded by
#     if not degraded_file.is_file(): sf.write(...)
# sbatch_ckpt_sweep_metrics.sh passed --reference-dir $EXP/evaluation/references
# for every checkpoint, so the first checkpoint to run created those files and
# every later one reused them. ViSQOL therefore re-scored the FIRST checkpoint's
# audio at every step and came back byte-identical (e.g. +Gen: 4.2798 at
# 150k/180k/185k/190k/195k). PESQ, WER, SIM, UTMOS and STOI are unaffected --
# they read the generated wavs directly and never touch degraded16.
#
# Not affected: evaluation_steps/ from the Aug 31 sweep, which already used
# per-step reference dirs (verified in its visqol_pairs.csv paths), and the
# canonical evaluation/metrics numbers, which were computed before any sweep.
#
# THE REPAIR. Re-run PESQ against a PER-CHECKPOINT reference dir on fsx scratch,
# which regenerates correct degraded16 copies and a pairs CSV pointing at them,
# then re-run ViSQOL and re-aggregate. PESQ must be moved aside first: it resumes
# from its jsonl, and with all 2620 cut_ids already present it would write no
# reference files at all.
#
# PESQ is recomputed as a CONTROL: it should come back bit-identical. If it does
# not, the premise that only ViSQOL was affected is wrong and the job fails loud.
#
#   ARM=librispeech_salmonn2_06b_resid_b05 STEPS="150000 180000 185000 190000 195000" \
#     sbatch run/sbatch_fix_visqol.sh
set -uo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
VISQOL_SRC=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/evaluation/tools
REF_SCRATCH=${REF_SCRATCH:-/genai/fsx-project/yangxiaoyu/scratch/ckpt_sweep_refs}
export VISQOL_ROOT=$VISQOL_SRC/visqol
export VISQOL_BIN=$VISQOL_SRC/bin/visqol

ARM=${ARM:?set ARM}
STEPS=${STEPS:?set STEPS}
NPROC=${NPROC:-28}
declare -A EXPECT=( [test-clean]=2620 [test-other]=2939 )

for r in /storage/home/yangxiaoyu/experiments/hifi-gan \
         /genai/fsx-project/yangxiaoyu/experiments/hifi-gan; do
  if [ -d "$r/$ARM" ]; then EXP_ROOT=$r/$ARM; break; fi
done
[ -n "${EXP_ROOT:-}" ] || { echo "FATAL: no experiment dir for $ARM" >&2; exit 1; }
CONFIG=$REPO/config_${ARM}_16k.json
[ -f "$CONFIG" ] || { echo "FATAL: missing $CONFIG" >&2; exit 1; }

cd "$REPO"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
echo "arm=$ARM steps='$STEPS' exp_root=$EXP_ROOT"

rc=0
for step in $STEPS; do
  g=$(printf 'g_%08d' "$step")
  OUT=$EXP_ROOT/ckpt_sweep/$g
  M=$OUT/metrics
  REF=$REF_SCRATCH/$ARM/$g
  [ -d "$M" ] || { echo "== $g: no metrics dir, skipping"; continue; }
  for subset in test-clean test-other; do
    n=$(find "$OUT/generated/$subset" -name '*_resynthesized.wav' 2>/dev/null | wc -l)
    [ "$n" = "${EXPECT[$subset]}" ] || { echo "== $g/$subset: $n wavs, need ${EXPECT[$subset]}"; rc=1; continue; }

    old_pesq=$("$MOSS_PY" -c "
import json,sys
try: print(json.load(open('$M/${subset}_pesq_summary.json'))['scores']['mean'])
except Exception: print('none')")

    echo "=== $g $subset: reset stale PESQ/ViSQOL outputs $(date)"
    for f in "$M/${subset}_pesq.jsonl" "$M/${subset}_pesq_summary.json" \
             "$M/${subset}_visqol_pairs.csv" "$M/${subset}_visqol.csv"; do
      [ -e "$f" ] && mv -f "$f" "$f.sharedref"
    done
    mkdir -p "$REF"

    echo "=== $g $subset: PESQ with per-checkpoint refs $(date)"
    "$MOSS_PY" evaluate_pesq.py \
      --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" --generated-dir "$OUT/generated" \
      --reference-dir "$REF" \
      --output-jsonl "$M/${subset}_pesq.jsonl" \
      --output-summary "$M/${subset}_pesq_summary.json" \
      --visqol-pairs-csv "$M/${subset}_visqol_pairs.csv" \
      --config "$CONFIG" --num-workers 32 || { rc=1; continue; }

    # Control: PESQ never read degraded16, so it must be unchanged.
    "$MOSS_PY" - "$M/${subset}_pesq_summary.json" "$old_pesq" "$g/$subset" <<'PY' || rc=1
import json, sys
new = json.load(open(sys.argv[1]))["scores"]["mean"]
old = sys.argv[2]
if old == "none":
    print(f"  PESQ control {sys.argv[3]}: no prior value, new={new:.6f}"); sys.exit(0)
same = abs(new - float(old)) < 1e-9
print(f"  PESQ control {sys.argv[3]}: {'MATCH' if same else 'CHANGED'} "
      f"old={float(old):.6f} new={new:.6f}")
sys.exit(0 if same else 1)
PY

    echo "=== $g $subset: ViSQOL $(date)"
    bash "$REPO/run/visqol_parallel.sh" \
      "$M/${subset}_visqol_pairs.csv" "$M/${subset}_visqol.csv" "$NPROC" || rc=1

    "$MOSS_PY" aggregate_evaluation.py --name "$subset" \
      --pesq-summary "$M/${subset}_pesq_summary.json" \
      --utmos-summary "$M/${subset}_utmos_summary.json" \
      --visqol-csv "$M/${subset}_visqol.csv" \
      --wer-summary "$M/${subset}_wer_summary.json" \
      --stoi-summary "$M/${subset}_stoi_summary.json" \
      --sim-summary "$M/${subset}_sim_summary.json" \
      --output "$M/${subset}_summary.json" || rc=1
  done
  rm -rf "$REF"
done

# The bug's signature was identical ViSQOL across steps. Assert it is gone: with
# >1 step repaired, all-equal means the repair did not take.
echo "### post-repair check $(date)"
"$MOSS_PY" - "$EXP_ROOT" "$STEPS" <<'PY' || rc=1
import json, os, sys
root, steps = sys.argv[1], sys.argv[2].split()
bad = False
for sub in ("test-clean", "test-other"):
    vals = []
    for s in steps:
        f = os.path.join(root, "ckpt_sweep", "g_%08d" % int(s), "metrics",
                         f"{sub}_summary.json")
        if os.path.exists(f):
            v = json.load(open(f)).get("visqol_speech", {})
            vals.append((int(s) // 1000, v.get("mean"), v.get("count")))
    if not vals:
        continue
    uniq = {v for _, v, _ in vals if v is not None}
    counts = {c for _, _, c in vals}
    ok = len(uniq) == len(vals)
    bad |= not ok
    print(f"  {sub}: " + "  ".join(f"{k}k={v:.4f}" for k, v, _ in vals if v))
    print(f"     {'ok' if ok else 'FAIL'} {len(uniq)} distinct of {len(vals)}; counts={counts}")
sys.exit(1 if bad else 0)
PY

echo "### exit=$rc $(date)"
exit $rc
