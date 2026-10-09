#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH -J hfg_spear_test
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/logs/%x_%j.log

set -euo pipefail

# Compute nodes inherit an unreachable proxy; drop it so the UTMOS step's
# torch.hub download (tarepan/SpeechMOS) can reach GitHub.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
ENCODER_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
EXP_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256
EVAL_ROOT=$EXP_ROOT/evaluation
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
ENCODER_REPO=/storage/home/yangxiaoyu/workspace/unified_encoder
ENCODER_CKPT=$ENCODER_REPO/spear_gen/exp-95m-uni-v2-spear-cb8-csv256-ds1-w2v2-token-mixing/iter-100000-avg-2.pt
VOCODER_CKPT=$EXP_ROOT/checkpoints/g_00200000
export TORCH_HOME=$EVAL_ROOT/torch_cache

mkdir -p "$EVAL_ROOT/generated" "$EVAL_ROOT/metrics" "$EXP_ROOT/features"
cd "$REPO"

CUDA_VISIBLE_DEVICES=0 "$ENCODER_PY" extract_spear_features.py \
  --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-clean.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$EXP_ROOT/features" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-duration 300 --num-workers 8 --device cuda &
clean_extract=$!
CUDA_VISIBLE_DEVICES=1 "$ENCODER_PY" extract_spear_features.py \
  --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$EXP_ROOT/features" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-duration 300 --num-workers 8 --device cuda &
other_extract=$!
wait "$clean_extract"
wait "$other_extract"

"$ENCODER_PY" verify_spear_features.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-clean.jsonl.gz" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --features-dir "$EXP_ROOT/features" \
  --num-workers 16 --check-finite

CUDA_VISIBLE_DEVICES=0 "$ENCODER_PY" inference_spear.py \
  --checkpoint-file "$VOCODER_CKPT" \
  --input-features-dir "$EXP_ROOT/features/test-clean" \
  --output-dir "$EVAL_ROOT/generated/test-clean" --device cuda \
  --skip-existing &
clean_synthesis=$!
CUDA_VISIBLE_DEVICES=1 "$ENCODER_PY" inference_spear.py \
  --checkpoint-file "$VOCODER_CKPT" \
  --input-features-dir "$EXP_ROOT/features/test-other" \
  --output-dir "$EVAL_ROOT/generated/test-other" --device cuda \
  --skip-existing &
other_synthesis=$!
wait "$clean_synthesis"
wait "$other_synthesis"

# Prefetch the UTMOS hub model once so the two parallel workers below don't
# race on torch.hub download/extraction into the shared cache.
"$MOSS_PY" -c "import torch; torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True); print('prefetched UTMOS', flush=True)"

CUDA_VISIBLE_DEVICES=0 "$MOSS_PY" evaluate_utmos.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-clean.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --generated-dir "$EVAL_ROOT/generated" \
  --output-jsonl "$EVAL_ROOT/metrics/test-clean_utmos.jsonl" \
  --output-summary "$EVAL_ROOT/metrics/test-clean_utmos_summary.json" \
  --device cuda &
clean_utmos=$!
CUDA_VISIBLE_DEVICES=1 "$MOSS_PY" evaluate_utmos.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --generated-dir "$EVAL_ROOT/generated" \
  --output-jsonl "$EVAL_ROOT/metrics/test-other_utmos.jsonl" \
  --output-summary "$EVAL_ROOT/metrics/test-other_utmos_summary.json" \
  --device cuda &
other_utmos=$!
wait "$clean_utmos"
wait "$other_utmos"
