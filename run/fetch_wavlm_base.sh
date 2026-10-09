#!/usr/bin/env bash
#SBATCH -A genai_interns
# a100_dev, not cpu_lowest: this is a 377 MB download that takes ~2 min, and the
# cpu partition is routinely saturated (a probe job sat PENDING for 30 min while
# this was written). a100_dev accepts single-GPU jobs and starts in seconds. The
# GPU goes unused - see run/paths.sh.
#SBATCH -q a100_dev
#SBATCH -p a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:20:00
#SBATCH -J hfg_fetch_wavlm
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# One-shot: materialise microsoft/wavlm-base as a local model directory for
# extract_wavlm_features.py --wavlm-dir.
#
# Idempotent: exits early if the directory already has a config.json.

set -euo pipefail

# Compute nodes inherit an unreachable proxy; drop it so huggingface.co resolves.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
MODEL_ID=${MODEL_ID:-microsoft/wavlm-base}
WAVLM_DIR=${WAVLM_DIR:-/genai/fsx-project/yangxiaoyu/checkpoints/wavlm-base}
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface

mkdir -p "$WAVLM_DIR" "$HF_HOME"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
echo "model_id=$MODEL_ID -> $WAVLM_DIR"

echo "=== fsx headroom (the feature tree needs ~260 GiB) ==="
df -h /genai/fsx-project | tail -2

if [[ -f "$WAVLM_DIR/config.json" ]]; then
  echo "already present, skipping download"
else
  "$PY" - "$MODEL_ID" "$WAVLM_DIR" <<'PY'
import json
import os
import sys

import transformers
from huggingface_hub import HfApi
from transformers import AutoFeatureExtractor, WavLMModel

model_id, destination = sys.argv[1], sys.argv[2]

model = WavLMModel.from_pretrained(model_id)# Not optional: this writes preprocessor_config.json, which is the authority
# wavlm_encoder.py reads do_normalize from.
feature_extractor = AutoFeatureExtractor.from_pretrained(model_id)

model.save_pretrained(destination)
feature_extractor.save_pretrained(destination)

commit = HfApi().model_info(model_id).sha
with open(os.path.join(destination, "PROVENANCE.json"), "w") as stream:
    json.dump(
        {
            "model_id": model_id,
            "commit_sha": commit,
            "transformers_version": transformers.__version__,
            "hidden_size": model.config.hidden_size,
            "num_hidden_layers": model.config.num_hidden_layers,
            "feat_extract_norm": model.config.feat_extract_norm,
            "do_stable_layer_norm": model.config.do_stable_layer_norm,
            "conv_kernel": list(model.config.conv_kernel),
            "conv_stride": list(model.config.conv_stride),
            "do_normalize": feature_extractor.do_normalize,
            "return_attention_mask": feature_extractor.return_attention_mask,
        },
        stream,
        indent=2,
        sort_keys=True,
    )
print("model_id            :", model_id)
print("commit_sha          :", commit)
print("hidden_size         :", model.config.hidden_size)
print("num_hidden_layers   :", model.config.num_hidden_layers)
print("feat_extract_norm   :", model.config.feat_extract_norm)
print("do_stable_layer_norm:", model.config.do_stable_layer_norm)
print("conv_kernel         :", list(model.config.conv_kernel))
print("conv_stride         :", list(model.config.conv_stride))
print("do_normalize        :", feature_extractor.do_normalize)
print("return_attn_mask    :", feature_extractor.return_attention_mask)
PY
fi

echo "=== contents ==="
ls -la "$WAVLM_DIR"
echo "complete date=$(date)"
