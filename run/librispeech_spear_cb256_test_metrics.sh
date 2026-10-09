#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q cpu_lowest
#SBATCH --cpus-per-task=32
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH -J hfg_spear_metrics
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/logs/%x_%j.log

set -euo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
EXP_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256
EVAL_ROOT=$EXP_ROOT/evaluation
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
VISQOL_ROOT=$EVAL_ROOT/tools/visqol
VISQOL=$EVAL_ROOT/tools/bin/visqol

cd "$REPO"
for subset in test-clean test-other; do
  "$PY" evaluate_pesq.py \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
    --audio-root "$AUDIO_ROOT" --generated-dir "$EVAL_ROOT/generated" \
    --reference-dir "$EVAL_ROOT/references" \
    --output-jsonl "$EVAL_ROOT/metrics/${subset}_pesq.jsonl" \
    --output-summary "$EVAL_ROOT/metrics/${subset}_pesq_summary.json" \
    --visqol-pairs-csv "$EVAL_ROOT/metrics/${subset}_visqol_pairs.csv" \
    --config config_librispeech_spear_cb256_16k.json \
    --num-workers 32

  (
    cd "$VISQOL_ROOT"
    "$VISQOL" \
      --batch_input_csv "$EVAL_ROOT/metrics/${subset}_visqol_pairs.csv" \
      --results_csv "$EVAL_ROOT/metrics/${subset}_visqol.csv" \
      --use_speech_mode
  )

  wer_args=()
  wer_summary="$EVAL_ROOT/metrics/${subset}_wer_summary.json"
  [[ -f "$wer_summary" ]] && wer_args=(--wer-summary "$wer_summary")
  "$PY" aggregate_evaluation.py --name "$subset" \
    --pesq-summary "$EVAL_ROOT/metrics/${subset}_pesq_summary.json" \
    --utmos-summary "$EVAL_ROOT/metrics/${subset}_utmos_summary.json" \
    --visqol-csv "$EVAL_ROOT/metrics/${subset}_visqol.csv" \
    "${wer_args[@]}" \
    --output "$EVAL_ROOT/metrics/${subset}_summary.json"
done
