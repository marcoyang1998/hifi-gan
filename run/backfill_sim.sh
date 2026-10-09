#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH -J hfg_backfill_sim
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# Compute SIM (WavCube Table 1 speaker similarity) for completed experiments.
#
#   sbatch run/backfill_sim.sh <exp> [<exp> ...]
#   SIM_EMBEDDER=wavlm-base-plus-sv sbatch run/backfill_sim.sh <exp> [<exp> ...]
#
# Takes an explicit experiment list so the sweep can be split across two jobs:
# a100_genai_interns_high caps a user at 64 GPUs and 10 submitted jobs, and we
# routinely sit at both, so two 2-GPU jobs schedule far sooner than one wide one.
# ~15-20 min per experiment (two unbatched WavLM-large forwards per utterance,
# split across the two GPUs by subset). The wavlm-base-plus-sv embedder is a
# 12-layer base model and runs several times faster than that.
#
# SIM_EMBEDDER picks the speaker embedder and defaults to `ecapa` (UniSpeech
# WavLM-large + ECAPA-TDNN, 256-d) -- the F5-TTS / Seed-TTS protocol, and the
# only one comparable with WavCube's 0.678, so it is what the SIM column of
# RESULTS.md means. `wavlm-base-plus-sv` is HF microsoft/wavlm-base-plus-sv, a
# 512-d x-vector on a DIFFERENT COSINE SCALE (same-speaker threshold 0.86): a
# useful independent second opinion, never a drop-in for the same column. Its
# scores land in separate `_wavlmsv` files so the two can coexist per experiment.
#
# Idempotent: evaluate_sim.py resumes from its per-utterance JSONL.

set -uo pipefail

# Compute nodes inherit an unreachable proxy; drop it in case the SV checkpoint
# still has to be fetched.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
SPEAR_GEN_TTS=${SPEAR_GEN_TTS:-/storage/home/yangxiaoyu/workspace/unified_encoder/spear_gen_tts}
SIM_SCRIPT=$SPEAR_GEN_TTS/evaluate_sim.py
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
# Experiments live under EITHER root -- pre-existing arms on home, newer ones on
# fsx (see pipeline_common.sh for why). Probe per arm, same order as there, so a
# name present in both resolves to the same directory the pipeline used.
EXPERIMENT_ROOTS=(
  /storage/home/yangxiaoyu/experiments/hifi-gan
  /genai/fsx-project/yangxiaoyu/experiments/hifi-gan
)
LOG_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface

# This script is standalone (no EXP_NAME), so it does not source
# pipeline_common.sh; keep the two SIM_EMBEDDER blocks in step. SIM_TAG is empty
# for ecapa because every existing <subset>_sim.jsonl came from that embedder.
SIM_EMBEDDER=${SIM_EMBEDDER:-ecapa}
case "$SIM_EMBEDDER" in
  ecapa)              SIM_TAG="" ;;
  wavlm-base-plus-sv) SIM_TAG="_wavlmsv" ;;
  *) echo "FATAL: SIM_EMBEDDER=$SIM_EMBEDDER is not one of ecapa, wavlm-base-plus-sv" >&2
     exit 1 ;;
esac

[[ -f $SIM_SCRIPT ]] || { echo "FATAL: $SIM_SCRIPT not found" >&2; exit 1; }
[[ $# -gt 0 ]] || { echo "usage: $0 <exp> [<exp> ...]" >&2; exit 2; }

cd "$REPO"
mkdir -p "$LOG_ROOT/logs"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
echo "embedder: $SIM_EMBEDDER (files tagged '${SIM_TAG:-<none>}')"
echo "experiments: $*"

# Prefetch once: the two per-subset workers would otherwise race on one local_dir.
"$MOSS_PY" - "$SPEAR_GEN_TTS" "$SIM_EMBEDDER" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from wavlm_sv import ensure_embedder
print("SIM embedder {}: {}".format(sys.argv[2], ensure_embedder(sys.argv[2])), flush=True)
PY

failed=()
experiments=("$@")
for exp in "${experiments[@]}"; do
  eval_root=
  for root in "${EXPERIMENT_ROOTS[@]}"; do
    [[ -d $root/$exp ]] && { eval_root=$root/$exp/evaluation; break; }
  done
  if [[ -z $eval_root ]]; then
    echo "SKIP $exp: no experiment dir under ${EXPERIMENT_ROOTS[*]}" >&2
    failed+=("$exp:no-dir")
    continue
  fi
  if [[ ! -d $eval_root/generated ]]; then
    echo "SKIP $exp: no generated audio" >&2
    failed+=("$exp:no-audio")
    continue
  fi
  echo "=== $exp ($eval_root): $(date) ==="
  # No --reference-dir / --reference-map / --mismatch-control: that exact
  # combination is Table 1's SIM (generated vs the SAME utterance's original).
  pids=()
  subsets=(test-clean test-other)
  for index in 0 1; do
    subset=${subsets[$index]}
    CUDA_VISIBLE_DEVICES=$index "$MOSS_PY" "$SIM_SCRIPT" \
      --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" \
      --generated-dir "$eval_root/generated" \
      --generated-suffix _resynthesized \
      --embedder "$SIM_EMBEDDER" \
      --max-seconds 0 \
      --output-jsonl "$eval_root/metrics/${subset}_sim${SIM_TAG}.jsonl" \
      --output-summary "$eval_root/metrics/${subset}_sim${SIM_TAG}_summary.json" \
      --device cuda &
    pids+=($!)
  done
  # Wait on each pid individually; a bare `wait` would report only the last.
  for index in 0 1; do
    if ! wait "${pids[$index]}"; then
      echo "FAILED $exp/${subsets[$index]}" >&2
      failed+=("$exp/${subsets[$index]}:error")
    fi
  done
done

if [[ ${#failed[@]} -gt 0 ]]; then
  echo "=== ${#failed[@]} failures: ${failed[*]} ===" >&2
  exit 1
fi
echo "complete date=$(date)"
