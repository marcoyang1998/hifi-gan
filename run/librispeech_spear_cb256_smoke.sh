#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_dev
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH -J hfg_spear_smoke
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/logs/%x_%j.log

set -euo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
EXP_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/preflight
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
ENCODER_REPO=/storage/home/yangxiaoyu/workspace/unified_encoder
ENCODER_CKPT=$ENCODER_REPO/spear_gen/exp-95m-uni-v2-spear-cb8-csv256-ds1-w2v2-token-mixing/iter-100000-avg-2.pt

mkdir -p "$EXP_ROOT/features" "$EXP_ROOT/checkpoints"
cd "$REPO"

"$PY" extract_spear_features.py \
  --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$EXP_ROOT/features" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-cuts 100 --max-duration 100 \
  --num-workers 8 --device cuda

"$PY" extract_spear_features.py \
  --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$EXP_ROOT/features" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-duration 100 \
  --num-workers 8 --device cuda

"$PY" verify_spear_features.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --features-dir "$EXP_ROOT/features" \
  --max-cuts 100 --num-workers 8 --check-finite

"$PY" train.py \
  --config config_librispeech_spear_cb256_16k.json \
  --input_training_manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --input_validation_manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
  --audio_root "$AUDIO_ROOT" --input_features_dir "$EXP_ROOT/features" \
  --training_num_files 100 --validation_num_files 20 \
  --checkpoint_path "$EXP_ROOT/checkpoints" --training_epochs 100 \
  --max_steps 100 --stdout_interval 10 --summary_interval 10 \
  --checkpoint_interval 100 --validation_interval 100 --keep_last_k 1
