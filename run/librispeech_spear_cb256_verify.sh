#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_dev
#SBATCH -p a100
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH -J hfg_spear_verify
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/logs/%x_%j.log

set -euo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
EXP_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech

cd "$REPO"
"$PY" verify_spear_features.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_dev-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" \
  --features-dir "$EXP_ROOT/features" \
  --num-workers 32 \
  --check-finite
