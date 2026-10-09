#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=4:00:00
#SBATCH -J hfg_restore_features
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log
#
# Rebuild the TRAIN splits of one pruned feature tree, and nothing else.
#
#   sbatch --export=ALL,ARM=<tree>,ENCODER_CKPT=<ckpt> run/sbatch_restore_train_features.sh
#
# The inverse of run/prune_train_features.sh. Written 2026-09-18 after that
# script's --apply removed librispeech_salmonn2_cb256_recon_lam05_pclean01_resid_b05's
# train splits at 02:11:04Z while librispeech_s2residb05big_cos200k was training
# THROUGH A SYMLINK into them; the run died at step 172300 of 200000 with a
# FileNotFoundError out of a DataLoader worker.
#
# WHY NOT ./run/submit_pipeline.sh <exp> <ckpt> extract, which RESTORE.md
# suggests: the pipeline CHAINS. extract sbatch's verify, which sbatch's
# train_eval, and for an arm that already has g_00200000 that lands in the
# EVAL half -- re-synthesising and re-scoring a published arm's evaluation/
# directory as a side effect of a disk restore. The extraction command below is
# pipeline_extract.sh's, verbatim; only the chaining is dropped.
#
# THE REAL HAZARD IS SILENT: features extracted with the wrong encoder, arch or
# bottleneck width have the right shape and dtype, so training resumes happily
# on a tree that no longer matches the 170k of optimisation already spent on it.
# Nothing downstream would flag it. Stage 1 therefore re-extracts a split that
# SURVIVED the prune and compares it against the bytes still on disk, and
# refuses to touch the train splits unless they agree.
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

ARM=${ARM:?set ARM to the feature tree to restore}
ENCODER_CKPT=${ENCODER_CKPT:?set ENCODER_CKPT, see RESTORE.md in the tree}
BOTTLENECK_DIM=${BOTTLENECK_DIM:-0}
ENCODER_ARCH=${ENCODER_ARCH:-default}

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
ENCODER_REPO=/storage/home/yangxiaoyu/workspace/unified_encoder
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
FEATURES_DIR=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan/$ARM
CHECK_SPLIT=${CHECK_SPLIT:-dev-clean}

cd "$REPO"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
echo "arm=$ARM arch=$ENCODER_ARCH bottleneck=$BOTTLENECK_DIM"
echo "encoder=$ENCODER_CKPT"

# FEATURES_DIR must be a real directory, never a symlink: writing through one
# would rebuild some OTHER arm's tree. Same rule as prune_train_features.sh's
# check (1), for the same reason and in the opposite direction.
[[ -L $FEATURES_DIR ]] && { echo "FATAL: $FEATURES_DIR is a symlink" >&2; exit 1; }
[[ -d $FEATURES_DIR ]] || { echo "FATAL: no tree at $FEATURES_DIR" >&2; exit 1; }
[[ -e $ENCODER_CKPT ]] || { echo "FATAL: no encoder at $ENCODER_CKPT" >&2; exit 1; }
[[ -d $FEATURES_DIR/$CHECK_SPLIT ]] || {
  echo "FATAL: $CHECK_SPLIT was not kept, so the parameters cannot be verified" >&2; exit 1; }

NPROC=${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}
echo "using $NPROC GPUs"
df -h /genai/fsx-project | tail -1

extract() {  # extract <output-dir> <manifest> [<manifest> ...]
  local out=$1; shift
  local args=()
  for m in "$@"; do args+=(--input-manifest "$MANIFEST_ROOT/librispeech_cuts_${m}.jsonl.gz"); done
  "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
    extract_spear_features.py \
    --checkpoint "$ENCODER_CKPT" \
    --encoder-repo "$ENCODER_REPO" \
    "${args[@]}" \
    --audio-root "$AUDIO_ROOT" \
    --output-dir "$out" \
    --output-format safetensors \
    --storage-dtype bfloat16 \
    --inference-dtype bfloat16 \
    --max-duration 300 \
    --num-workers 8 \
    --bottleneck-dim "$BOTTLENECK_DIM" --encoder-arch "$ENCODER_ARCH" \
    --device cuda
}

# ------------------------------------------------- stage 1: prove the parameters
SCRATCH=/genai/fsx-project/yangxiaoyu/scratch/hfg_restore_check_${SLURM_JOB_ID:-manual}
rm -rf "$SCRATCH"; mkdir -p "$SCRATCH"
echo; echo "=== stage 1: re-extract $CHECK_SPLIT and compare against the surviving bytes: $(date) ==="
extract "$SCRATCH" "$CHECK_SPLIT"

"$PY" - "$SCRATCH/$CHECK_SPLIT" "$FEATURES_DIR/$CHECK_SPLIT" <<'PY'
import os, sys
import torch
from safetensors.torch import load_file

# NOT bit-equality, and the difference matters. extract_spear_features.py batches
# dynamically by --max-duration, so which utterances share a batch -- and hence
# how much padding each one sees -- depends on the manifest SET and the rank
# count. The original tree was built from three manifests at once
# (train-all-shuf + dev-clean + dev-other, see pipeline_extract.sh); this check
# re-extracts one split alone, so the batches cannot match and a padding-
# sensitive conv encoder returns slightly different values for identical inputs.
# Measured 2026-09-18 on the correct parameters: worst cosine 0.998103, worst
# rel L1 0.042091, mean 0.009021 -- against 2613 of 2703 files failing exact
# equality. An exact test therefore proves nothing and blocks everything.
#
# The thresholds are spear_gen_postbn/_verify_live_vs_cached.py's, which were
# calibrated on this exact question. They separate the two cases by a wide
# margin, so this is a real test and not a rubber stamp:
#   right checkpoint : worst cosine 0.997672, worst rel L1 0.05969
#   wrong checkpoint : worst cosine 0.919281, worst rel L1 0.45341
MIN_COSINE, MAX_REL_L1 = 0.995, 0.08

fresh, kept = sys.argv[1], sys.argv[2]
names = sorted(
    os.path.relpath(os.path.join(root, f), fresh)
    for root, _, files in os.walk(fresh) for f in files if f.endswith(".safetensors"))
if not names:
    raise SystemExit("FATAL: stage 1 produced no features")
cosines, rels, bad = [], [], []
for name in names:
    a = load_file(os.path.join(fresh, name))["features"].float()
    b_path = os.path.join(kept, name)
    if not os.path.isfile(b_path):
        bad.append("%s: absent from the kept tree" % name); continue
    b = load_file(b_path)["features"].float()
    if a.shape != b.shape:
        bad.append("%s: shape %s vs %s" % (name, tuple(a.shape), tuple(b.shape))); continue
    c = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()
    r = ((a - b).abs().sum() / b.abs().sum()).item()
    cosines.append(c); rels.append(r)
    if c < MIN_COSINE or r > MAX_REL_L1:
        bad.append("%s: cosine %.6f, rel L1 %.6f" % (name, c, r))
if cosines:
    print("compared %d files: cosine min %.6f mean %.6f | rel L1 max %.6f mean %.6f"
          % (len(cosines), min(cosines), sum(cosines) / len(cosines),
             max(rels), sum(rels) / len(rels)))
if bad:
    print("OUTSIDE THE ENVELOPE (%d):" % len(bad))
    for line in bad[:10]:
        print("   " + line)
    raise SystemExit(
        "FATAL: these parameters do NOT reproduce the surviving tree. Rebuilding\n"
        "the train splits with them would leave a tree that silently disagrees\n"
        "with the checkpoints already trained on it. Fix ENCODER_CKPT /\n"
        "ENCODER_ARCH / BOTTLENECK_DIM before retrying.")
print("stage 1 PASSED: same encoder, within the padding-context envelope")
PY
rm -rf "$SCRATCH"

# ------------------------------------------------------ stage 2: the train splits
# train-all-shuf, NOT the three per-split manifests: it is the union of all three
# (28539 + 104014 + 148688 = 281241) and it is the manifest the original
# extraction used, so the dynamic batching -- and therefore the padding context
# -- comes out as close to the original as it can without also rewriting
# dev-clean/dev-other. Those are deliberately left alone: every published and
# dev_select number in this project was measured on the bytes currently there,
# and re-extracting them to chase bit-equality on the TRAIN side would put the
# measurement inputs at risk to protect the less sensitive ones.
echo; echo "=== stage 2: rebuild the train splits: $(date) ==="
extract "$FEATURES_DIR" train-all-shuf

echo; echo "=== stage 3: verify: $(date) ==="
INPUT_CHANNELS=$("$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['input_channels'])" \
  "$REPO/config_${ARM}_16k.json" 2>/dev/null || echo "")
for split in train-clean-100 train-clean-360 train-other-500; do
  printf "  %-18s %s files\n" "$split" "$(find "$FEATURES_DIR/$split" -name '*.safetensors' | wc -l)"
done
total=$(find "$FEATURES_DIR"/train-clean-100 "$FEATURES_DIR"/train-clean-360 \
             "$FEATURES_DIR"/train-other-500 -name '*.safetensors' | wc -l)
echo "  total $total (RESTORE.md recorded 281241)"
[[ $total -eq 281241 ]] || { echo "FATAL: expected 281241 files, got $total" >&2; exit 1; }

if [[ -n $INPUT_CHANNELS ]]; then
  "$PY" verify_spear_features.py \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
    --audio-root "$AUDIO_ROOT" --features-dir "$FEATURES_DIR" \
    --input-channels "$INPUT_CHANNELS" --frame-formula spear \
    --num-workers 16 --check-finite
fi

# The tree is whole again, so the marker must go or the next reader will think
# the train splits are still missing.
rm -f "$FEATURES_DIR/RESTORE.md"
echo "restored $ARM date=$(date)"
df -h /genai/fsx-project | tail -1
