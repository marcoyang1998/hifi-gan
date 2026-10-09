#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_shared
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=2:00:00
#SBATCH -J hfg_mvq_acc
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# Step 0 of the Unit HiFi-GAN experiment: which encoder checkpoint should produce
# the MVQ tokens, and how much does reading the predictor out of the stored bf16
# tree change the argmax?
#
# Only one GPU is used. a100_genai_shared enforces MinTRESPerJob gres/gpu=2, so
# asking for two is the price of running here at all; a100_dev is single-GPU but
# its 2-node cap is shared with the training jobs and is usually saturated.

set -euo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
ENCODER_REPO=/storage/home/yangxiaoyu/workspace/unified_encoder
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
CB_DIR=/genai/fsx-project/yangxiaoyu/codebook_indexes/salmonn2-8b-cb8-csz256

EXP=${EXP:-librispeech_salmonn2_cb256_recon_lam05_pclean01_align}
ENCODER_DIR=${ENCODER_DIR:-/genai/fsx-project/yangxiaoyu/checkpoints/unified_encoder/exp-95m-uni-v2-salmonn2-cb8-csz256-ds1-w2v2-token-mixing-recon-lam05-pclean01-align}
SUBSET=${SUBSET:-dev-clean}
FEATURES_DIR=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan/$EXP
OUT_DIR=/storage/home/yangxiaoyu/experiments/hifi-gan/$EXP/mvq

AVG2=$ENCODER_DIR/iter-100000-avg-2.pt
RAW=$ENCODER_DIR/checkpoint-100000.pt

mkdir -p "$OUT_DIR" /storage/home/yangxiaoyu/experiments/hifi-gan/logs
cd "$REPO"

echo "host=$(hostname) date=$(date) exp=$EXP subset=$SUBSET"
export PYTHONWARNINGS=ignore

CUDA_VISIBLE_DEVICES=0 "$PY" tools/eval_mvq_accuracy.py \
  --teacher-manifest "$CB_DIR/librispeech-${SUBSET}_with_cb.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" \
  --features-dir "$FEATURES_DIR" \
  --encoder-repo "$ENCODER_REPO" \
  --config "avg2_stored=$AVG2" \
  --config "avg2_fp32=$AVG2:$AVG2" \
  --config "last_fp32=$RAW:$RAW" \
  --agreement avg2_stored,avg2_fp32 \
  --agreement avg2_fp32,last_fp32 \
  --output-json "$OUT_DIR/${SUBSET}_mvq_accuracy.json" \
  --device cuda

echo "done date=$(date)"
