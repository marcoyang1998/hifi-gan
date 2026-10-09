#!/usr/bin/env bash
# Launch the combined HiFi-GAN pipeline for one experiment.
#
#   ./run/submit_pipeline.sh <exp_name> <encoder_ckpt> [stage]
#
# Stages chain themselves (each job sbatch's the next on success), so only one
# job sits in the queue at a time instead of six competing for the
# a100_genai_interns_high 10-job submit cap:
#
#   extract (8 GPU) -> verify (CPU) -> train_eval (2 GPU) -> metrics (CPU)
#                                          \__ dispatches metrics early so
#                                              PESQ/ViSQOL overlap UTMOS/WER
#
# Pass a stage name to enter partway (e.g. after fixing a failure):
#   ./run/submit_pipeline.sh my_exp /path/ckpt.pt train_eval
#
# Requires config_<exp_name>_16k.json to exist in the repo root.
#
# For an encoder trained with a learned bottleneck, name its width so the extract
# stage reads that head instead of the 512-d trunk (it refuses rather than
# guessing), and make sure the config's input_channels says the same:
#   BOTTLENECK_DIM=128 ./run/submit_pipeline.sh <exp> <ckpt>
#
# For a plain HuggingFace WavLM instead of a spear_gen encoder, pass the model
# DIRECTORY as <encoder_ckpt>. The width comes from the model, so BOTTLENECK_DIM
# and ENCODER_ARCH do not apply. EXP_ROOT_BASE is needed because collect_results.py
# only scans the home experiment root:
#   FRONTEND=wavlm EXP_ROOT_BASE=/storage/home/yangxiaoyu/experiments/hifi-gan \
#     ./run/submit_pipeline.sh librispeech_wavlm_base \
#     /genai/fsx-project/yangxiaoyu/checkpoints/wavlm-base smoke


set -euo pipefail

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
EXP_NAME=${1:?usage: $0 <exp_name> <encoder_ckpt> [stage]}
ENCODER_CKPT=${2:?usage: $0 <exp_name> <encoder_ckpt> [stage]}
STAGE=${3:-extract}

case "$STAGE" in
  smoke|extract|verify|train_eval|metrics) ;;
  *) echo "unknown stage: $STAGE (smoke|extract|verify|train_eval|metrics)" >&2; exit 2 ;;
esac

CONFIG=$REPO/config_${EXP_NAME}_16k.json
[[ -f "$CONFIG" ]] || { echo "missing config: $CONFIG" >&2; exit 1; }
# -e, not -f: FRONTEND=wavlm passes a model DIRECTORY here, not a .pt file.
[[ -e "$ENCODER_CKPT" ]] || echo "WARNING: $ENCODER_CKPT not visible from here (expected from the sandbox; compute nodes see fsx)" >&2

# Must stay in lockstep with the identical block in run/pipeline_common.sh --
# this script only needs EXP_ROOT to mkdir the log dir and to place the first
# job's -o, but if the two disagree the stages log somewhere other than where
# they work. New arms go to fsx (1 TB home quota); arms that already exist on
# home stay there so resumes and move_train_eval_qos.sh re-entries still find
# their checkpoints. Override with EXP_ROOT_BASE.
EXP_ROOT_HOME=/storage/home/yangxiaoyu/experiments/hifi-gan
EXP_ROOT_FSX=/genai/fsx-project/yangxiaoyu/experiments/hifi-gan
if [ -n "${EXP_ROOT_BASE:-}" ]; then
    EXP_ROOT=$EXP_ROOT_BASE/$EXP_NAME
elif [ -d "$EXP_ROOT_HOME/$EXP_NAME" ]; then
    EXP_ROOT=$EXP_ROOT_HOME/$EXP_NAME
else
    EXP_ROOT=$EXP_ROOT_FSX/$EXP_NAME
fi
mkdir -p "$EXP_ROOT/logs"
# There is no `set -e` in this script, and fsx is NOT mounted in the login
# sandbox (the ENCODER_CKPT warning above says as much), so a mkdir onto the fsx
# root fails there and would otherwise let every later stage inherit a path that
# does not exist. Fail loudly instead.
[[ -d "$EXP_ROOT/logs" ]] || {
    echo "FATAL: cannot create $EXP_ROOT/logs" >&2
    echo "  fsx is not mounted in the sandbox -- submit from a compute node," >&2
    echo "  or set EXP_ROOT_BASE=$EXP_ROOT_HOME to keep this arm on home." >&2
    exit 1; }

# Short, unique-ish job prefix so squeue stays readable. Truncation can collide
# for experiments that differ only in a late suffix (pclean00 vs pclean01 both
# truncate to the same 12 chars), so allow an explicit override:
#   JOB_PREFIX=hfg_spearpc00 ./run/submit_pipeline.sh <exp> <ckpt>
JOB_PREFIX=${JOB_PREFIX:-hfg_$(echo "$EXP_NAME" | sed 's/^librispeech_//; s/salmonn2_cb256_//; s/[^a-zA-Z0-9]//g' | cut -c1-12)}

# SBATCH_EXTRA lets a caller override resource requests without editing the
# stage scripts, e.g. when a100_genai_interns_high is near its per-user GPU cap
# (MaxTRESPerUser gres/gpu=64) and the 8-GPU extract will not fit:
#   SBATCH_EXTRA="--gres=gpu:a100:4" ./run/submit_pipeline.sh <exp> <ckpt> extract
read -r -a extra_args <<< "${SBATCH_EXTRA:-}"

# EXCLUDE_NODES applies to this stage AND is propagated to every later stage by
# submit_next, so a bad node stays blacklisted for the whole chain:
#   EXCLUDE_NODES=a100-102-043 ./run/submit_pipeline.sh <exp> <ckpt>
exclude_args=()
[[ -n ${EXCLUDE_NODES:-} ]] && exclude_args=(--exclude="$EXCLUDE_NODES")

# Unit (discrete MVQ token) vocoder. EMIT=tokens swaps the extract and verify
# stages for the token equivalents; TOKEN_SOURCE picks whose tokens.
# SOURCE_FEATURES_DIR is the continuous tree the student tokens are derived from
# and is NOT derivable from EXP_NAME, which by then names the token tree:
#
#   EMIT=tokens TOKEN_SOURCE=predicted \
#   SOURCE_FEATURES_DIR=/genai/.../embeddings/hifi-gan/<base> \
#     ./run/submit_pipeline.sh <base>_units <ckpt>
#
# Use a distinct EXP_NAME per arm (<base>_units, <base>_units_oracle). CONFIG,
# FEATURES_DIR and EXP_ROOT all derive from it, so reusing the base name would
# point the run at the finished continuous experiment's directory.
EMIT=${EMIT:-features}
if [[ $EMIT == tokens && $EXP_NAME != *_units* ]]; then
  echo "WARNING: EMIT=tokens but EXP_NAME=$EXP_NAME does not look like a token" >&2
  echo "         experiment. FEATURES_DIR and EXP_ROOT derive from EXP_NAME, so" >&2
  echo "         this may point at a continuous run's tree." >&2
fi

jid=$(sbatch --parsable \
  --export=ALL,EXP_NAME="$EXP_NAME",ENCODER_CKPT="$ENCODER_CKPT",JOB_PREFIX="$JOB_PREFIX",MAX_STEPS="${MAX_STEPS:-200000}",EXCLUDE_NODES="${EXCLUDE_NODES:-}",BOTTLENECK_DIM="${BOTTLENECK_DIM:-0}",ENCODER_ARCH="${ENCODER_ARCH:-default}",FRONTEND="${FRONTEND:-spear}",WAVLM_LAYER="${WAVLM_LAYER:-12}",EXP_ROOT_BASE="${EXP_ROOT_BASE:-}",TRAIN_EVAL_QOS="${TRAIN_EVAL_QOS:-}",NOISE_ALPHA_MAX="${NOISE_ALPHA_MAX:-0}",EMIT="$EMIT",TOKEN_SOURCE="${TOKEN_SOURCE:-predicted}",SOURCE_FEATURES_DIR="${SOURCE_FEATURES_DIR:-}",CB_DIR="${CB_DIR:-/genai/fsx-project/yangxiaoyu/codebook_indexes/salmonn2-8b-cb8-csz256}",QUANTIZER_PATH="${QUANTIZER_PATH:-}",SKIP_EXTRACT="${SKIP_EXTRACT:-0}",TRAIN_ONLY="${TRAIN_ONLY:-0}" \
  -J "${JOB_PREFIX}_${STAGE}" \
  -o "$EXP_ROOT/logs/%x_%j.log" \
  "${exclude_args[@]}" \
  "${extra_args[@]}" \
  "$REPO/run/pipeline_${STAGE}.sh")

echo "exp=$EXP_NAME stage=$STAGE job=$jid prefix=$JOB_PREFIX${EXCLUDE_NODES:+ exclude=$EXCLUDE_NODES}"
echo "logs: $EXP_ROOT/logs/"
