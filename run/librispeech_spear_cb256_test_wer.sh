#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=6:00:00
#SBATCH -J hfg_spear_wer
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/logs/%x_%j.log

set -euo pipefail

# Compute nodes inherit an unreachable proxy; drop it so HF can fetch the model.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
EXP_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256
EVAL_ROOT=$EXP_ROOT/evaluation
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
WHISPER_MODEL=openai/whisper-large-v3
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface   # shared cache, see run/paths.sh

mkdir -p "$EVAL_ROOT/metrics" "$HF_HOME"
cd "$REPO"

# Prefetch the model once so the two parallel workers don't race on download.
"$MOSS_PY" - "$WHISPER_MODEL" <<'PY'
import sys
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
model = sys.argv[1]
AutoProcessor.from_pretrained(model)
AutoModelForSpeechSeq2Seq.from_pretrained(model)
print("prefetched", model, flush=True)
PY

CUDA_VISIBLE_DEVICES=0 "$MOSS_PY" evaluate_wer.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-clean.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --generated-dir "$EVAL_ROOT/generated" \
  --model "$WHISPER_MODEL" \
  --output-jsonl "$EVAL_ROOT/metrics/test-clean_wer.jsonl" \
  --output-summary "$EVAL_ROOT/metrics/test-clean_wer_summary.json" \
  --device cuda &
clean_wer=$!
CUDA_VISIBLE_DEVICES=1 "$MOSS_PY" evaluate_wer.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --generated-dir "$EVAL_ROOT/generated" \
  --model "$WHISPER_MODEL" \
  --output-jsonl "$EVAL_ROOT/metrics/test-other_wer.jsonl" \
  --output-summary "$EVAL_ROOT/metrics/test-other_wer_summary.json" \
  --device cuda &
other_wer=$!
wait "$clean_wer"
wait "$other_wer"

echo "=== WER summaries ==="
for subset in test-clean test-other; do
  echo "--- $subset ---"
  "$MOSS_PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print('corpus WER: {:.4f}  ({} utts, {} errors)'.format(d['corpus_wer'], d['utterances'], d['errors']))" \
    "$EVAL_ROOT/metrics/${subset}_wer_summary.json"
done
