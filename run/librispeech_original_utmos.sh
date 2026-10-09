#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2:00:00
#SBATCH -J utmos_original
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_original_wer/logs/%x_%j.log

set -euo pipefail

# Natural-speech UTMOS topline. PESQ and ViSQOL are intentionally NOT run here:
# both are intrusive (reference-vs-degraded), so on original audio the two
# signals are identical and they return their maximum by construction
# (verified: PESQ-wb = 4.6439, ViSQOL ~= 5.0). UTMOS is non-intrusive, so it is
# the only one of the three that yields a meaningful number on clean speech.

# Compute nodes inherit an unreachable proxy; drop it for the torch.hub fetch.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
OUT_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_original_wer
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
export TORCH_HOME=/genai/fsx-project/yangxiaoyu/cache/torch   # shared, see run/paths.sh

mkdir -p "$OUT_ROOT/metrics" "$OUT_ROOT/logs"
cd "$REPO"

# Prefetch once so the two parallel workers don't race on the hub extraction.
"$MOSS_PY" -c "import torch; torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True); print('prefetched UTMOS', flush=True)"

CUDA_VISIBLE_DEVICES=0 "$MOSS_PY" evaluate_utmos.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-clean.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --use-original-audio \
  --output-jsonl "$OUT_ROOT/metrics/test-clean_utmos.jsonl" \
  --output-summary "$OUT_ROOT/metrics/test-clean_utmos_summary.json" \
  --device cuda &
clean=$!
CUDA_VISIBLE_DEVICES=1 "$MOSS_PY" evaluate_utmos.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --use-original-audio \
  --output-jsonl "$OUT_ROOT/metrics/test-other_utmos.jsonl" \
  --output-summary "$OUT_ROOT/metrics/test-other_utmos_summary.json" \
  --device cuda &
other=$!
wait "$clean"
wait "$other"

echo "=== natural-speech UTMOS topline ==="
for subset in test-clean test-other; do
  "$MOSS_PY" -c "import json,sys; d=json.load(open(sys.argv[1])); s=d['scores']; print('$subset: UTMOS {:.3f} +/- {:.3f}  ({} utts)'.format(s['mean'], s['std'], s['count']))" \
    "$OUT_ROOT/metrics/${subset}_utmos_summary.json"
done
