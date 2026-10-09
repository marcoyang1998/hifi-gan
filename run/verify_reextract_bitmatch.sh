#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_shared
#SBATCH -p a100
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH -J reextract_check
#SBATCH -o /storage/home/yangxiaoyu/experiments/_diskscan/reextract_check_%j.log
#
# Prove the recovery path BEFORE deleting any train features.
#
# Re-extracts a handful of TRAIN cuts for librispeech_salmonn2_cb256_recon_lam005 - one of the four
# experiments queued for pruning - into a scratch directory, and byte-compares against the features
# already on disk. If they are bit-identical then "we can just re-extract it" is demonstrated rather
# than assumed, which is the whole basis for treating the deletion as reversible.
#
# It also covers a specific regression risk: spear_encoder.py recently gained the _ARCHITECTURES
# registry and an --encoder-arch flag. The "default" entry is supposed to reproduce the previous
# hardcoded Zipformer config exactly. These trees were built by the OLD code, so a bit-match is a
# direct check that the refactor left the default path untouched.
#
# Must run on GPU: the stored features were produced on GPU, and CPU kernels would differ in the
# low bits for reasons that have nothing to do with the question being asked.

set -uo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
EXP=librispeech_salmonn2_cb256_recon_lam005
STORED=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan/$EXP
SCRATCH=/genai/fsx-project/yangxiaoyu/embeddings/_reextract_check/$EXP
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
ENCODER_REPO=/storage/home/yangxiaoyu/workspace/unified_encoder
ENCODER_CKPT=$ENCODER_REPO/checkpoints/exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam005/iter-100000-avg-2.pt

echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
[ -f "$ENCODER_CKPT" ] || { echo "FATAL: encoder checkpoint missing: $ENCODER_CKPT" >&2; exit 1; }
[ -d "$STORED/train-clean-100" ] || { echo "FATAL: stored train features already gone" >&2; exit 1; }

rm -rf "$SCRATCH"
mkdir -p "$SCRATCH"
cd "$REPO"

# Single rank on purpose. --max-cuts is a plain head-N of the manifest, so one worker gives a
# deterministic, easily-located subset; sharding across ranks would not.
echo "=== re-extracting 20 train cuts ==="
"$PY" extract_spear_features.py \
  --checkpoint "$ENCODER_CKPT" \
  --encoder-repo "$ENCODER_REPO" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" \
  --output-dir "$SCRATCH" \
  --output-format safetensors \
  --storage-dtype bfloat16 \
  --inference-dtype bfloat16 \
  --max-duration 300 \
  --max-cuts 20 \
  --num-workers 8 \
  --device cuda 2>&1 | tail -5

echo
echo "=== comparing against stored features ==="
"$PY" - "$SCRATCH" "$STORED" <<'PY'
import sys, pathlib, hashlib
import torch
from safetensors.torch import load_file

scratch, stored = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
new = sorted(scratch.rglob("*.safetensors"))
if not new:
    print("FATAL: re-extraction produced no files"); sys.exit(1)

identical = differing = missing = 0
worst = 0.0
for f in new:
    rel = f.relative_to(scratch)
    old = stored / rel
    if not old.is_file():
        print(f"  MISSING in stored tree: {rel}"); missing += 1; continue
    a, b = f.read_bytes(), old.read_bytes()
    if hashlib.sha256(a).hexdigest() == hashlib.sha256(b).hexdigest():
        identical += 1
    else:
        differing += 1
        ta = load_file(str(f))["features"].float()
        tb = load_file(str(old))["features"].float()
        if ta.shape != tb.shape:
            print(f"  SHAPE MISMATCH {rel}: {tuple(ta.shape)} vs {tuple(tb.shape)}")
            worst = float("inf")
        else:
            d = (ta - tb).abs().max().item()
            worst = max(worst, d)
            print(f"  bytes differ {rel}: max|diff| = {d:.3e}")

print()
print(f"compared {len(new)} files: {identical} bit-identical, {differing} differing, {missing} missing")
if differing == 0 and missing == 0:
    print("RESULT: PASS - re-extraction reproduces the stored features exactly.")
    print("        Deleting train splits is reversible.")
    sys.exit(0)
print(f"RESULT: NOT BIT-IDENTICAL (worst max|diff| = {worst:.3e})")
print("        bf16 has ~3 decimal digits; differences <1e-2 are rounding-level and still fine")
print("        for re-training, but anything larger means the extraction path has changed.")
sys.exit(2)
PY
rc=$?
echo
echo "=== cleaning up scratch ==="
rm -rf "$SCRATCH"
echo "exit=$rc date=$(date)"
exit $rc
