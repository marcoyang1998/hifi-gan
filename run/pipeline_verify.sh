#!/usr/bin/env bash
#SBATCH -A genai_interns
# verify_spear_features.py opens safetensors with device="cpu" and only runs
# torch.isfinite, so this needs no GPU - and it does not request one. a100_dev has
# no MinTRESPerJob (unlike a100_genai_interns_high, which rejects <2 GPUs), so a
# 0-GPU job is accepted and runs on an a100 node using CPUs only. Verified: test
# job 397953 landed on a100-031-202 reporting "No devices found".
#
# NOT cpu_lowest, despite this being CPU work. That QOS is priority 10 against
# a100_dev's 100, its GrpTRES cpu=192 is shared across ALL users, and the cpu
# partition is 4 nodes of which 2 are usually draining. Wave-2 verify jobs 397379/
# 397381/397911 sat PENDING there while the a100 partition had idle nodes.
#
# The cost is a100_dev's node=2 cap, which counts every job you have in that QOS:
# at most two of these run concurrently, the rest queue. Fine for a ~20 min stage,
# which is why metrics (hours, because ViSQOL is single-threaded) does NOT share
# this QOS - see pipeline_metrics.sh.
#SBATCH -q cpu_lowest
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
# Short, because a long TimeLimit is what blocks backfill: extract job 397141 was
# quoted a 1.5 h wait at --time=12:00:00 and started within 4 min once lowered.
#SBATCH --time=1:00:00
#SBATCH -J hfg_verify
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

set -euo pipefail
source /storage/home/yangxiaoyu/workspace/hifi-gan/run/pipeline_common.sh

cd "$REPO"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none} exp=$EXP_NAME"

VERIFY_ARGS=(--input-channels "$VERIFY_DIM" --expect-dtype "$VERIFY_DTYPE"
             --frame-formula "$FRAME_FORMULA")
if [[ $EMIT == tokens ]]; then
  # The token analogue of --check-finite: shape and frame count cannot tell a
  # valid argmax from a truncated write or a wrong codebook size.
  VERIFY_ARGS+=(--codebook-size "$CODEBOOK_SIZE")
else
  VERIFY_ARGS+=(--check-finite)
fi

"$ENCODER_PY" verify_spear_features.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_dev-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" \
  --features-dir "$FEATURES_DIR" \
  --num-workers 32 \
  "${VERIFY_ARGS[@]}"

submit_next pipeline_train_eval.sh >/dev/null
echo "complete date=$(date)"
