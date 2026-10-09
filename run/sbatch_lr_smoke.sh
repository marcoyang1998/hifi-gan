#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=1:00:00
#SBATCH -J hfg_lrsmoke
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log
#
# Proves the opt-in lr schedule in train.py is actually wired up, BEFORE ~391
# GPU-hours of training. Ported from
# unified_encoder/spear_gen_postbn/run/sbatch_lr_smoke.sh, which caught the two
# bugs below in the sibling trainer.
#
# Two 60-step runs in parallel, one per GPU (2 GPUs also satisfies this QOS's
# MinTRESPerJob=2). CUDA_VISIBLE_DEVICES scopes each to one device, so
# h.num_gpus = torch.cuda.device_count() = 1 and neither run goes through DDP.
#
#   A: cosine, the new arm's config -- lr_g must equal 2e-4 * lr_multiplier(step, 20, 60, 0.1)
#   B: exponential, C0's config and no new flags -- lr_g must follow the legacy
#      per-data-epoch 2e-4 * 0.999^(epoch - 1), bit for bit
#
# TWO ASSERTIONS CARRY THE WHOLE TEST, and nothing else in the repo covers them:
#
#   lr_d == lr_g on every row. optim_d.step() runs AHEAD of optim_g.step(), so an
#   lr assignment placed beside optim_g would leave the discriminator a step
#   behind and completely unwarmed, and no metric would notice.
#
#   The cosine run CROSSES DATA-EPOCH BOUNDARIES (200 files / batch 8 = 25 steps
#   per epoch, so 60 steps spans three). ExponentialLR.get_lr multiplies
#   group["lr"], so an unguarded scheduler_g.step() at the end of each epoch
#   would scale whatever the cosine had just written. Sizing this run to stay
#   inside one epoch would silently disarm that check -- hence the explicit
#   epoch-span assertion below.
set -uo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
FEATURES=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan/librispeech_s2residb05big_cos200k
# A real pre-v3 checkpoint, for the "cosine job pointed at a flat-lr directory"
# guard. Loading the published C0 rather than a fabricated dict is the point:
# the guard keys off the ABSENCE of a field, which only a genuine old file has.
C0_DO=/genai/fsx-project/yangxiaoyu/experiments/hifi-gan/librispeech_salmonn2_cb256_recon_lam05_pclean01_resid_b05_big/checkpoints/do_00200000

COS_CONFIG=$REPO/config_librispeech_s2residb05big_cos200k_16k.json
EXP_CONFIG=$REPO/config_librispeech_salmonn2_cb256_recon_lam05_pclean01_resid_b05_big_16k.json

SCRATCH=${SCRATCH:-/genai/fsx-project/yangxiaoyu/scratch/hfg_lrsmoke_${SLURM_JOB_ID:-manual}}
rm -rf "$SCRATCH"; mkdir -p "$SCRATCH/cosine" "$SCRATCH/exponential"
echo "scratch=$SCRATCH"

for path in "$COS_CONFIG" "$EXP_CONFIG" "$C0_DO" "$FEATURES" "$MANIFEST_ROOT"; do
  [[ -e $path ]] || { echo "FATAL: missing $path" >&2; exit 1; }
done
cd "$REPO"

# batch_size in the configs is the GLOBAL batch and these runs get ONE GPU each,
# so 256 would be 256 per rank. 8 also makes an epoch 25 steps against
# --training_num_files 200, which is what puts two epoch boundaries inside the
# 60 steps.
$PY - "$COS_CONFIG" "$SCRATCH/cosine_config.json" 8 <<'PY'
import json, sys
config = json.load(open(sys.argv[1]))
config["batch_size"] = int(sys.argv[3])
json.dump(config, open(sys.argv[2], "w"), indent=4)
PY
$PY - "$EXP_CONFIG" "$SCRATCH/exponential_config.json" 8 <<'PY'
import json, sys
config = json.load(open(sys.argv[1]))
config["batch_size"] = int(sys.argv[3])
json.dump(config, open(sys.argv[2], "w"), indent=4)
PY

common=(
  --input_training_manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz"
  --input_validation_manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz"
  --audio_root "$AUDIO_ROOT"
  --input_features_dir "$FEATURES"
  --training_num_files 200
  --validation_num_files 8
  --max_steps 60
  --stdout_interval 1
  --summary_interval 1000
  --validation_interval 100000
  --checkpoint_interval 30
  --keep_last_k 0
)

CUDA_VISIBLE_DEVICES=0 $PY train.py "${common[@]}" \
  --config "$SCRATCH/cosine_config.json" --checkpoint_path "$SCRATCH/cosine" \
  --lr-schedule cosine --lr-peak 2e-4 --lr-warmup-steps 20 --lr-final-ratio 0.1 \
  > "$SCRATCH/cosine.log" 2>&1 & pa=$!
CUDA_VISIBLE_DEVICES=1 $PY train.py "${common[@]}" \
  --config "$SCRATCH/exponential_config.json" --checkpoint_path "$SCRATCH/exponential" \
  > "$SCRATCH/exponential.log" 2>&1 & pb=$!

rc=0
wait $pa || { echo "COSINE RUN FAILED"; tail -40 "$SCRATCH/cosine.log"; rc=1; }
wait $pb || { echo "EXPONENTIAL RUN FAILED"; tail -40 "$SCRATCH/exponential.log"; rc=1; }
[ "$rc" = 0 ] || exit 1

echo; echo "=== schedule and batch lines from the two logs ==="
grep -hE "^(lr: |Batch size)" "$SCRATCH/cosine.log" "$SCRATCH/exponential.log"
echo; echo "=== parameter counts (generator_body must match C0's 33153794) ==="
grep -h "^parameters : " "$SCRATCH/cosine.log"

echo; echo "=== assertions ==="
$PY - "$SCRATCH" "$C0_DO" <<'PY'
import argparse, json, os, sys

import torch

from train import check_lr_resume, lr_multiplier
from utils import load_checkpoint

scratch, c0_do = sys.argv[1], sys.argv[2]
failures = []


def rows(name):
    path = os.path.join(scratch, name, "metrics.jsonl")
    out = []
    for line in open(path):
        record = json.loads(line)
        if record.get("type") == "train":
            out.append(record)
    return out


# ---------------------------------------------------------------- the cosine arm
cos = rows("cosine")
if len(cos) != 60:
    failures.append("cosine: %d train rows, want 60" % len(cos))
for r in cos:
    want = 2e-4 * lr_multiplier(r["step"], 20, 60, 0.1)
    if abs(r["lr_g"] - want) > 1e-18:
        failures.append("cosine step %d: lr_g %r != %r" % (r["step"], r["lr_g"], want))
    # The set_lr-placement bug lives here and nowhere else.
    if r["lr_d"] != r["lr_g"]:
        failures.append("cosine step %d: lr_d %r != lr_g %r" % (r["step"], r["lr_d"], r["lr_g"]))
if cos:
    epochs = sorted({r["epoch"] for r in cos})
    print("cosine  : n=%d  step1=%.6e  peak=%.6e  last=%.6e  epochs=%s"
          % (len(cos), cos[0]["lr_g"], max(r["lr_g"] for r in cos),
             cos[-1]["lr_g"], epochs))
    peak_step = max(cos, key=lambda r: r["lr_g"])["step"]
    print("          peak at step %d (want 20), ramping=%s"
          % (peak_step, [round(r["lr_g"], 12) for r in cos[:4]]))
    if peak_step != 20:
        failures.append("cosine: peak at step %d, want 20" % peak_step)
    if abs(max(r["lr_g"] for r in cos) - 2e-4) > 1e-18:
        failures.append("cosine: peak lr is not 2e-4")
    if abs(cos[-1]["lr_g"] - 2e-5) > 1e-18:
        failures.append("cosine: final lr is not 2e-5")
    # Without this the ExponentialLR guard is never exercised: a run that stays
    # inside one data epoch never reaches scheduler_g.step() at all.
    if len(epochs) < 2:
        failures.append(
            "cosine: ran inside a single data epoch (%s), so the per-epoch "
            "ExponentialLR guard was never reached -- this smoke is disarmed"
            % epochs)

# ----------------------------------------------------------- the exponential arm
# NOT a flat 2e-4: this run also spans three data epochs, and the whole point of
# the exponential path is that gamma still ticks ONCE PER EPOCH exactly as it
# did before the schedule existed. So assert the legacy sequence itself,
# 2e-4 * 0.999^(epoch - 1) -- which is both the "existing arms bit-reproduce"
# check and, at 1.998e-4 after 25 steps, a demonstration of why that trajectory
# is effectively flat over a real run.
exp = rows("exponential")
if len(exp) != 60:
    failures.append("exponential: %d train rows, want 60" % len(exp))
for r in exp:
    want = 2e-4 * 0.999 ** (r["epoch"] - 1)
    if r["lr_g"] != want:
        failures.append("exponential step %d (epoch %d): lr_g %r != %r"
                        % (r["step"], r["epoch"], r["lr_g"], want))
    if r["lr_d"] != r["lr_g"]:
        failures.append("exponential step %d: lr_d %r != lr_g" % (r["step"], r["lr_d"]))
if exp:
    by_epoch = {}
    for r in exp:
        by_epoch.setdefault(r["epoch"], r["lr_g"])
    print("exponent: n=%d  per-epoch lr %s (unchanged behaviour)"
          % (len(exp), {k: "%.9e" % v for k, v in sorted(by_epoch.items())}))
    if len(by_epoch) < 2:
        failures.append(
            "exponential: ran inside a single data epoch, so the legacy "
            "per-epoch decay was never exercised")

# --------------------------------------------------------- checkpoint round-trip
do_path = os.path.join(scratch, "cosine", "do_00000060")
if not os.path.isfile(do_path):
    failures.append("cosine: %s was never written" % do_path)
else:
    state = load_checkpoint(do_path, "cpu")
    expected = {
        "checkpoint_version": 3,
        "lr_schedule": "cosine",
        "lr_peak": 2e-4,
        "lr_warmup_steps": 20,
        "lr_final_ratio": 0.1,
        "lr_max_steps": 60,
        "batch_size": 8,
        "num_gpus": 1,
    }
    for key, want in expected.items():
        if state.get(key) != want:
            failures.append("do_00000060: %s=%r, want %r" % (key, state.get(key), want))
    print("checkpoint: v%s, schedule fields present" % state.get("checkpoint_version"))

    def a(**over):
        values = dict(lr_schedule="cosine", lr_peak=2e-4, lr_warmup_steps=20,
                      lr_final_ratio=0.1, max_steps=60)
        values.update(over)
        return argparse.Namespace(**values)

    try:
        check_lr_resume(state, a(), do_path, 8)
    except RuntimeError as error:
        failures.append("resume of its own checkpoint was refused: %s" % error)
    for label, kwargs, batch in (
            ("changed lr_peak", dict(lr_peak=8e-4), 8),
            ("changed horizon", dict(max_steps=200000), 8),
            ("changed schedule", dict(lr_schedule="exponential"), 8),
            ("changed batch", {}, 16)):
        try:
            check_lr_resume(state, a(**kwargs), do_path, batch)
        except RuntimeError:
            pass
        else:
            failures.append("resume with %s was NOT refused" % label)
    print("resume guards: own-checkpoint accepted, four mutations refused")

# -------------------------------------------- the real pre-v3 C0 directory guard
c0 = load_checkpoint(c0_do, "cpu")
if "lr_schedule" in c0:
    failures.append("%s already has lr_schedule; pick an older checkpoint" % c0_do)
try:
    check_lr_resume(c0, argparse.Namespace(
        lr_schedule="cosine", lr_peak=2e-4, lr_warmup_steps=5000,
        lr_final_ratio=0.1, max_steps=200000), c0_do, 256)
except RuntimeError as error:
    print("pre-v3 guard: cosine refused on the published C0 -- %s"
          % str(error).split(".")[0])
else:
    failures.append("a cosine job was ALLOWED to resume the published C0 directory")
try:
    check_lr_resume(c0, argparse.Namespace(
        lr_schedule="exponential", lr_peak=2e-4, lr_warmup_steps=0,
        lr_final_ratio=1.0, max_steps=200000), c0_do, 16)
except RuntimeError as error:
    failures.append("an exponential resume of the published C0 was refused: %s" % error)
else:
    print("pre-v3 guard: exponential resume of the published C0 still allowed")

if failures:
    print("\nFAILURES (%d):" % len(failures))
    for f in failures[:20]:
        print("  " + f)
    raise SystemExit(1)
print("\nSMOKE PASSED")
PY
rc=$?
echo "### exit=$rc $(date)"
[ "$rc" = 0 ] && rm -rf "$SCRATCH"
exit $rc
