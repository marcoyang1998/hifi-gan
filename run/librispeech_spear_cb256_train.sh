#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=48:00:00
#SBATCH -J hfg_spear_train
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/logs/%x_%j.log

set -euo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
EXP_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech

mkdir -p "$EXP_ROOT/checkpoints" "$EXP_ROOT/logs"
cd "$REPO"

echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
"$PY" -c "import torch; print(torch.__version__, torch.cuda.device_count(), 'GPUs')"

"$PY" train.py \
  --config config_librispeech_spear_cb256_16k.json \
  --input_training_manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --input_validation_manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
  --audio_root "$AUDIO_ROOT" \
  --input_features_dir "$EXP_ROOT/features" \
  --validation_num_files 200 \
  --validation_seed 1234 \
  --checkpoint_path "$EXP_ROOT/checkpoints" \
  --training_epochs 20 \
  --max_steps 200000 \
  --stdout_interval 50 \
  --summary_interval 100 \
  --checkpoint_interval 5000 \
  --validation_interval 5000 \
  --keep_last_k 5 \
  --milestone_interval 50000

echo "complete date=$(date)"
