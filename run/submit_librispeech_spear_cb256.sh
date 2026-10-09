#!/usr/bin/env bash

set -euo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
EXP_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256
mkdir -p "$EXP_ROOT/logs"

case "${1:-}" in
  smoke|extract|verify|train|test-synthesis|test-metrics|test-wer)
    stage=${1//-/_}
    sbatch "$REPO/run/librispeech_spear_cb256_${stage}.sh"
    ;;
  all)
    extract_job=$(sbatch --parsable "$REPO/run/librispeech_spear_cb256_extract.sh")
    verify_job=$(sbatch --parsable --dependency="afterok:$extract_job" \
      "$REPO/run/librispeech_spear_cb256_verify.sh")
    train_job=$(sbatch --parsable --dependency="afterok:$verify_job" \
      "$REPO/run/librispeech_spear_cb256_train.sh")
    echo "extract=$extract_job verify=$verify_job train=$train_job"
    ;;
  test-eval)
    setup_job=$(sbatch --parsable "$REPO/run/setup_evaluation_tools.sh")
    synthesis_job=$(sbatch --parsable \
      "$REPO/run/librispeech_spear_cb256_test_synthesis.sh")
    wer_job=$(sbatch --parsable --dependency="afterok:$synthesis_job" \
      "$REPO/run/librispeech_spear_cb256_test_wer.sh")
    metrics_job=$(sbatch --parsable \
      --dependency="afterok:$setup_job:$synthesis_job:$wer_job" \
      "$REPO/run/librispeech_spear_cb256_test_metrics.sh")
    echo "setup=$setup_job synthesis=$synthesis_job wer=$wer_job metrics=$metrics_job"
    ;;
  *)
    echo "usage: $0 {smoke|extract|verify|train|all|test-synthesis|test-wer|test-metrics|test-eval}" >&2
    exit 2
    ;;
esac
