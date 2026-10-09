#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH -J wer_original
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_original_wer/logs/%x_%j.log

set -euo pipefail

# Compute nodes inherit an unreachable proxy; drop it so HF can fetch the model.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
OUT_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_original_wer
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
WHISPER_MODEL=openai/whisper-large-v3
# One shared Whisper cache for every experiment (avoids a 2.9 GB copy each).
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface   # shared cache, see run/paths.sh

mkdir -p "$OUT_ROOT/metrics" "$OUT_ROOT/logs"
cd "$REPO"

CUDA_VISIBLE_DEVICES=0 "$MOSS_PY" evaluate_wer.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-clean.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --use-original-audio \
  --model "$WHISPER_MODEL" \
  --output-jsonl "$OUT_ROOT/metrics/test-clean_wer.jsonl" \
  --output-summary "$OUT_ROOT/metrics/test-clean_wer_summary.json" \
  --device cuda &
clean_wer=$!
CUDA_VISIBLE_DEVICES=1 "$MOSS_PY" evaluate_wer.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --use-original-audio \
  --model "$WHISPER_MODEL" \
  --output-jsonl "$OUT_ROOT/metrics/test-other_wer.jsonl" \
  --output-summary "$OUT_ROOT/metrics/test-other_wer_summary.json" \
  --device cuda &
other_wer=$!
wait "$clean_wer"
wait "$other_wer"

echo "=== original-audio WER (topline) ==="
for subset in test-clean test-other; do
  "$MOSS_PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print('$subset: corpus WER {:.4f}  ({} utts, {} errors)'.format(d['corpus_wer'], d['utterances'], d['errors']))" \
    "$OUT_ROOT/metrics/${subset}_wer_summary.json"
done
