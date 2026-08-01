#!/usr/bin/env bash

set -euo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
EXP_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256
mkdir -p "$EXP_ROOT/logs"

case "${1:-}" in
  smoke|extract|verify|train)
    sbatch "$REPO/run/librispeech_spear_cb256_${1}.sh"
    ;;
  all)
    extract_job=$(sbatch --parsable "$REPO/run/librispeech_spear_cb256_extract.sh")
    verify_job=$(sbatch --parsable --dependency="afterok:$extract_job" \
      "$REPO/run/librispeech_spear_cb256_verify.sh")
    train_job=$(sbatch --parsable --dependency="afterok:$verify_job" \
      "$REPO/run/librispeech_spear_cb256_train.sh")
    echo "extract=$extract_job verify=$verify_job train=$train_job"
    ;;
  *)
    echo "usage: $0 {smoke|extract|verify|train|all}" >&2
    exit 2
    ;;
esac
