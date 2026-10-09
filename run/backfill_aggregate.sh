#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q cpu_lowest
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
#SBATCH -J hfg_backfill_aggregate
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# Re-aggregate every experiment so the new STOI/SIM summaries reach
# <subset>_summary.json, then regenerate RESULTS.md.
#
# Submit with --dependency=afterany (NOT afterok) on the STOI and SIM backfills:
# a partial SIM sweep should still publish STOI rather than block the table.
# Each metric is folded in only if its summary exists, so this is safe to run at
# any point during the backfill and safe to re-run.

set -uo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
# collect_results.py reads TensorBoard for the validation-mel section, which
# only the encoder env has.
ENCODER_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
EXPERIMENT_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan

cd "$REPO"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"

reaggregated=0
for exp_dir in "$EXPERIMENT_ROOT"/*/; do
  exp=$(basename "$exp_dir")
  metrics=$exp_dir/evaluation/metrics
  [[ -d $metrics ]] || continue

  for subset in test-clean test-other; do
    pesq=$metrics/${subset}_pesq_summary.json
    utmos=$metrics/${subset}_utmos_summary.json
    visqol=$metrics/${subset}_visqol.csv
    # These three are required by aggregate_evaluation.py; without them this
    # experiment never had an aggregate row to begin with.
    [[ -f $pesq && -f $utmos && -f $visqol ]] || continue

    optional=()
    for pair in "wer:--wer-summary" "stoi:--stoi-summary" "sim:--sim-summary"; do
      name=${pair%%:*}
      flag=${pair##*:}
      path=$metrics/${subset}_${name}_summary.json
      [[ -f $path ]] && optional+=("$flag" "$path")
    done

    echo "=== aggregate $exp / $subset ==="
    if "$MOSS_PY" aggregate_evaluation.py --name "$subset" \
        --pesq-summary "$pesq" --utmos-summary "$utmos" --visqol-csv "$visqol" \
        "${optional[@]}" \
        --output "$metrics/${subset}_summary.json"; then
      reaggregated=$((reaggregated + 1))
    else
      echo "FAILED aggregate $exp/$subset" >&2
    fi
  done
done

echo "=== re-aggregated $reaggregated subset summaries ==="
echo "=== regenerating RESULTS.md: $(date) ==="
"$ENCODER_PY" collect_results.py
echo "complete date=$(date)"
