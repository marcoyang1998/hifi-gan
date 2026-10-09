#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_shared
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=6:00:00
#SBATCH -J hfg_mvq_fit
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# Fit an MVQ quantizer to the vocoder's OWN conditioning representation.
#
# The existing token arms route through SALMONN-2: the encoder's heads predict a
# teacher's codebook indexes, and that teacher's quantizer was fit to the
# teacher's space. Two lossy steps compound - the teacher tokenization is
# semantic and was never trained to support generation, and the teacher's
# quantizer itself keeps only ~60% of teacher variance
# (rel_reconstruction_loss=0.4018). Measured downstream, the best ANY direct-sum
# adapter can recover of the encoder latent from those tokens is R^2 ~= 0.45.
#
# Fitting to the 512-d trunk instead makes reconstruction of the thing the
# vocoder consumes the actual objective. Result is a self-contained codec:
# waveform -> encoder -> quantize -> 8 indexes per 20 ms frame (3.2 kbit/s).
#
# Only one GPU is used; a100_genai_shared requires two.

set -euo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
export PYTHONPATH=/storage/home/yangxiaoyu/workspace/icefall:${PYTHONPATH:-}
export PYTHONWARNINGS=ignore

EXP=${EXP:-librispeech_salmonn2_cb256_recon_lam05_pclean01_align}
FEATURES=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan/$EXP
QDIR=/genai/fsx-project/yangxiaoyu/quantizer
QPATH=${QPATH:-$QDIR/spear-align-h512-cb8-csz256-norm.pt}

# Balanced across all three train splits so the codebooks see the noisier
# 'other' condition too, not only clean speech. 50M frames over 8x256 = 2048
# centroids is ~24k frames each.
TRAIN_FRAMES=${TRAIN_FRAMES:-50000000}

mkdir -p "$QDIR" /storage/home/yangxiaoyu/experiments/hifi-gan/logs
cd "$REPO"
echo "host=$(hostname) date=$(date) exp=$EXP -> $QPATH"

CUDA_VISIBLE_DEVICES=0 "$PY" train_mvq_on_features.py \
  --features-dir "$FEATURES" \
  --quantizer-path "$QPATH" \
  --embedding-dim 512 --num-codebooks 8 --codebook-size 256 \
  --train-frames "$TRAIN_FRAMES" \
  --stats-frames 5000000 \
  --eval-frames 200000 \
  --holdout-files 200 \
  --shuffle-buffer-frames 2000000 \
  --batch-size 8192 \
  --normalize \
  --device cuda

echo "done date=$(date)"
ls -lh "$QPATH"
