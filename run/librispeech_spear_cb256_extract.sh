#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=12:00:00
#SBATCH -J hfg_spear_extract
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/logs/%x_%j.log

set -euo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
EXP_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
ENCODER_REPO=/storage/home/yangxiaoyu/workspace/unified_encoder
ENCODER_CKPT=$ENCODER_REPO/spear_gen/exp-95m-uni-v2-spear-cb8-csv256-ds1-w2v2-token-mixing/iter-100000-avg-2.pt

mkdir -p "$EXP_ROOT/features" "$EXP_ROOT/logs"
cd "$REPO"

echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
"$PY" -c "import torch; print(torch.__version__, torch.cuda.device_count(), 'GPUs')"

"$PY" -m torch.distributed.run --standalone --nproc_per_node=8 \
  extract_spear_features.py \
  --checkpoint "$ENCODER_CKPT" \
  --encoder-repo "$ENCODER_REPO" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_dev-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" \
  --output-dir "$EXP_ROOT/features" \
  --output-format safetensors \
  --storage-dtype bfloat16 \
  --inference-dtype bfloat16 \
  --max-duration 300 \
  --num-workers 8 \
  --device cuda

echo "complete date=$(date)"
