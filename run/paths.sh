#!/usr/bin/env bash
# Shared storage locations for HiFi-GAN experiments.
#
# Source this from run scripts:  source "$(dirname "$0")/paths.sh"
#
# Rationale
# ---------
# * Embeddings/features are large (~190 GB per experiment) and belong on the
#   project FSx filesystem, not under $HOME.
# * Model caches (Whisper, torch.hub/UTMOS) and the PCM16 references derive
#   from fixed inputs and are identical across experiments, so they live in one
#   shared place instead of being re-downloaded/re-written per experiment.
#
# Note: /genai/fsx-project is mounted on compute nodes only - it is not visible
# from the login sandbox, so inspect these paths via srun.

FSX_USER_ROOT=/genai/fsx-project/yangxiaoyu

# Per-experiment feature/embedding storage. Callers set EXP_NAME first.
FSX_FEATURES_ROOT=$FSX_USER_ROOT/embeddings/hifi-gan

# Shared model caches - one copy for every experiment.
SHARED_HF_HOME=$FSX_USER_ROOT/cache/huggingface
SHARED_TORCH_HOME=$FSX_USER_ROOT/cache/torch

# PCM16 references for PESQ/ViSQOL are NOT safely shareable across encoders:
# they are the source audio sliced at `representation_audio_offset`, which is
# encoder-specific (480 for the spear_gen fbank frontend, 0 for WavCube). Two
# encoders can therefore produce equal-length but time-shifted references, and
# the length check in evaluate_pesq.py would not catch the mismatch. Keep them
# per-experiment under $EVAL_ROOT/references.

export HF_HOME=$SHARED_HF_HOME
export TORCH_HOME=$SHARED_TORCH_HOME

# ---------------------------------------------------------------------------
# Scheduling convention
# ---------------------------------------------------------------------------
# Short CPU-bound stages (e.g. verify) should NOT go to cpu_lowest: that queue
# is frequently saturated, so a 25-minute integrity check can sit pending for
# hours and block the multi-hour training job that depends on it. Run them on a
# GPU node via the high-priority a100_dev QOS instead - the GPU goes unused,
# but the job starts in seconds:
#
#   #SBATCH -q a100_dev
#   #SBATCH -p a100
#   #SBATCH --gres=gpu:a100:1
#   #SBATCH --time=1:00:00      # keep short; long walltimes hurt backfill
#
# a100_dev allows single-GPU jobs (unlike a100_genai_interns_high, which has
# MinTRESPerJob gres/gpu=2) and is capped at gres/gpu=16, node=2 per user.

