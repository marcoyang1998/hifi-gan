#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q cpu_lowest
#SBATCH --cpus-per-task=32
#SBATCH --mem=80G
#SBATCH --time=4:00:00
#SBATCH -J hfg_backfill_stoi
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# Compute STOI for every completed experiment. STOI was added after these runs
# finished, but their generated + original audio is all retained, so no
# resynthesis is needed. ~15-30 s per subset, so the whole sweep is minutes.
#
# Idempotent: evaluate_stoi.py appends to a per-utterance JSONL keyed on cut_id
# and skips what is already there, so resubmitting after a preemption resumes.

set -uo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
STOI_PY=${STOI_PY:-/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python}
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
EXPERIMENT_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan
EXPECTED_CLEAN=2620
EXPECTED_OTHER=2939

export OMP_NUM_THREADS=1   # 32 workers each spawning BLAS threads is a thread storm
cd "$REPO"
mkdir -p "$EXPERIMENT_ROOT/logs"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"

failed=()
for exp_dir in "$EXPERIMENT_ROOT"/*/; do
  exp=$(basename "$exp_dir")
  config=$REPO/config_${exp}_16k.json
  eval_root=$exp_dir/evaluation
  [[ -f $config ]] || continue
  [[ -d $eval_root/generated ]] || continue

  for subset in test-clean test-other; do
    expected=$EXPECTED_CLEAN
    [[ $subset == test-other ]] && expected=$EXPECTED_OTHER
    # A short generated tree yields a partial mean that still looks plausible,
    # so refuse rather than publish it.
    found=$(find "$eval_root/generated/$subset" -name '*_resynthesized.wav' 2>/dev/null | wc -l)
    if [[ $found -ne $expected ]]; then
      echo "SKIP $exp/$subset: $found generated wavs, expected $expected" >&2
      failed+=("$exp/$subset:incomplete($found)")
      continue
    fi

    echo "=== $exp / $subset: $(date) ==="
    if ! "$STOI_PY" evaluate_stoi.py \
        --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
        --audio-root "$AUDIO_ROOT" \
        --generated-dir "$eval_root/generated" \
        --config "$config" \
        --also-unaligned \
        --output-jsonl "$eval_root/metrics/${subset}_stoi.jsonl" \
        --output-summary "$eval_root/metrics/${subset}_stoi_summary.json" \
        --num-workers 32; then
      echo "FAILED $exp/$subset" >&2
      failed+=("$exp/$subset:error")
    fi
  done
done

# Ground-truth topline (the paper's "Ground Truth" row, STOI 1.00). This
# experiment has no generated audio and keeps its metrics under metrics/, not
# evaluation/metrics/ - collect_results.py reads both.
gt=$EXPERIMENT_ROOT/librispeech_original_wer/metrics
if [[ -d $gt ]]; then
  for subset in test-clean test-other; do
    echo "=== ground-truth topline / $subset: $(date) ==="
    "$STOI_PY" evaluate_stoi.py \
      --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" --use-original-audio \
      --output-jsonl "$gt/${subset}_stoi.jsonl" \
      --output-summary "$gt/${subset}_stoi_summary.json" \
      --num-workers 32 || failed+=("ground-truth/$subset:error")
  done
fi

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "=== ${#failed[@]} failures: ${failed[*]} ===" >&2
  exit 1
fi
echo "complete date=$(date)"
