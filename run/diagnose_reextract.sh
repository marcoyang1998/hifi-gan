#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_shared
#SBATCH -p a100
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1:00:00
#SBATCH -J reextract_diag
#SBATCH -o /storage/home/yangxiaoyu/experiments/_diskscan/reextract_diag_%j.log
#
# The bit-match check failed (19/20 files differ, max|diff| up to 0.45) even after matching
# --inference-dtype bfloat16 to the original run. Before concluding that re-extraction cannot
# reproduce the stored features, separate three explanations:
#
#   A. NON-DETERMINISM - extraction does not even reproduce ITSELF run to run.
#   B. BATCH COMPOSITION - the original ran 8 ranks over the full manifest, so each utterance sat
#      in a different batch with different padding. If the model is not padding-invariant, the
#      same audio gives different features depending on what it was batched with. One file DID
#      come out bit-identical last time, which is exactly what this hypothesis predicts.
#   C. A REAL REGRESSION in the extraction path.
#
# Run 1 and run 2 use identical settings, so run1-vs-run2 isolates (A). Run 3 forces one utterance
# per batch (--max-duration tiny), so run3-vs-run1 probes (B). All three against the stored tree
# tells us whether ANY configuration reproduces the original.
#
# Also reports RMS and relative error, not just max|diff|. A max over ~150k values (300 frames x
# 512 channels) can be far out in the tail while the bulk is negligible; the previous check could
# not distinguish "benign jitter" from "actually wrong".

set -uo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
EXP=librispeech_salmonn2_cb256_recon_lam005
STORED=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan/$EXP
BASE=/genai/fsx-project/yangxiaoyu/embeddings/_reextract_check
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
ENCODER_REPO=/storage/home/yangxiaoyu/workspace/unified_encoder
ENCODER_CKPT=$ENCODER_REPO/checkpoints/exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam005/iter-100000-avg-2.pt

echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
cd "$REPO"
rm -rf "$BASE"; mkdir -p "$BASE"

run_extract() {  # <outdir> <max-duration>
  "$PY" extract_spear_features.py \
    --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
    --audio-root "$AUDIO_ROOT" --output-dir "$1" \
    --output-format safetensors --storage-dtype bfloat16 --inference-dtype bfloat16 \
    --max-duration "$2" --max-cuts 20 --num-workers 8 --device cuda >/dev/null 2>&1
}

echo "=== run1: max-duration 300 (as original) ==="; run_extract "$BASE/run1" 300
echo "=== run2: identical to run1 ==="            ; run_extract "$BASE/run2" 300
echo "=== run3: max-duration 20 (1 utt/batch) ===" ; run_extract "$BASE/run3" 20

"$PY" - "$BASE" "$STORED" <<'PY'
import sys, pathlib, hashlib
import torch
from safetensors.torch import load_file

base, stored = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])

def cmp(a_dir, b_dir, label):
    files = sorted(a_dir.rglob("*.safetensors"))
    if not files:
        print(f"{label}: NO FILES"); return
    ident = 0; stats = []
    for f in files:
        rel = f.relative_to(a_dir); other = b_dir / rel
        if not other.is_file(): continue
        if hashlib.sha256(f.read_bytes()).hexdigest() == hashlib.sha256(other.read_bytes()).hexdigest():
            ident += 1; stats.append((0.0, 0.0, 0.0)); continue
        ta = load_file(str(f))["features"].float(); tb = load_file(str(other))["features"].float()
        if ta.shape != tb.shape:
            print(f"  {rel}: SHAPE {tuple(ta.shape)} vs {tuple(tb.shape)}"); continue
        d = (ta - tb).abs()
        rms = d.pow(2).mean().sqrt().item()
        stats.append((d.max().item(), rms, rms / tb.pow(2).mean().sqrt().item()))
    n = len(stats)
    mx = max(s[0] for s in stats); rms = sum(s[1] for s in stats)/n; rel = sum(s[2] for s in stats)/n
    print(f"{label}: {ident}/{n} bit-identical | max|diff| {mx:.3e} | mean RMS {rms:.3e} | mean relative RMS {rel:.2%}")
    return ident, n

print()
print("=== comparisons ===")
cmp(base/"run1", base/"run2",  "run1 vs run2   (determinism, same settings)")
cmp(base/"run1", base/"run3",  "run1 vs run3   (batch composition: 300s vs 20s)")
cmp(base/"run1", stored,       "run1 vs STORED (reproduce original, 300s)")
cmp(base/"run3", stored,       "run3 vs STORED (reproduce original, 1/batch)")
print()
print("READING IT:")
print("  run1==run2 bit-identical  -> extraction is deterministic; differences vs stored are")
print("                               batch composition, which is benign for re-training.")
print("  run1!=run2                -> extraction is non-deterministic run to run, so the stored")
print("                               features were never exactly reproducible in the first place.")
print("  relative RMS <~1%         -> features are equivalent for training purposes.")
PY

echo
rm -rf "$BASE"
echo "done date=$(date)"
