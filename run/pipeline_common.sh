#!/usr/bin/env bash
# Shared configuration and helpers for the combined pipeline (see submit_pipeline.sh).
#
# Every pipeline_*.sh sources this. EXP_NAME and ENCODER_CKPT arrive through the
# environment (sbatch --export), which is what lets one set of scripts drive any
# experiment instead of cloning seven files per run.

: "${EXP_NAME:?EXP_NAME must be set (sbatch --export=ALL,EXP_NAME=...)}"
: "${ENCODER_CKPT:?ENCODER_CKPT must be set (sbatch --export=ALL,ENCODER_CKPT=...)}"

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
ENCODER_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python

# ---- libnppicc.so.12 shim for MOSS_PY (WER via transformers' Whisper pipeline) ----
# The cluster moved to CUDA 13 on 2026-09-03. torchcodec 0.9.1+cu128 links
# libnppicc.so.12 and declares NO runtime deps, so pip never installed nvidia-npp
# into moss-audio -- it was silently relying on system CUDA 12. Nodes now ship only
# .so.13, which cannot satisfy a .so.12 soname, so every WER call fails.
#
# The failure is INVISIBLE: evaluate_wer.py catches the per-batch exception, writes an
# error record per utterance and exits 0, so the job reports success with corpus_wer
# null while SIM and UTMOS (which never touch torchcodec) look normal.
#
# Sourced by pipeline_{extract,train_eval,metrics,verify,smoke}.sh, so this one export
# covers the whole pipeline family. Private --target install; moss-audio is shared with
# running jobs and must not be pip-installed into.
_NPP=/home/yangxiaoyu/workspace/unified_encoder/.npp_shim/nvidia/npp/lib
if [ -d "$_NPP" ]; then
  export LD_LIBRARY_PATH="$_NPP${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
else
  echo "WARNING: no libnppicc.so.12 shim at $_NPP -- WER will fail silently on CUDA-13 nodes." >&2
fi

AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
ENCODER_REPO=/storage/home/yangxiaoyu/workspace/unified_encoder

FEATURES_DIR=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan/$EXP_NAME

# EXPERIMENT ROOT: NEW ARMS GO TO fsx, PRE-EXISTING ONES STAY WHERE THEY ARE.
#
# /storage/home is a 40 T mount but carries a 1 TB PER-USER QUOTA that `df` does
# not show -- home was at 568 GB of it with this directory alone accounting for
# 162 GB, and a full home is what killed pre-training job 422433. fsx-project has
# no such cap. So new experiments are written to fsx.
#
# The choice is made PER ARM rather than globally on purpose. Flipping the root
# unconditionally would point all 76 existing arms at a path that does not exist:
# a resumed pipeline or a `move_train_eval_qos.sh` re-entry would find no
# checkpoints and silently start over. Testing for the home directory first means
# an arm that already lives there keeps working untouched, and only genuinely new
# names land on fsx. Override with EXP_ROOT_BASE to force either way.
EXP_ROOT_HOME=/storage/home/yangxiaoyu/experiments/hifi-gan
EXP_ROOT_FSX=/genai/fsx-project/yangxiaoyu/experiments/hifi-gan
if [ -n "${EXP_ROOT_BASE:-}" ]; then
    EXP_ROOT=$EXP_ROOT_BASE/$EXP_NAME
elif [ -d "$EXP_ROOT_HOME/$EXP_NAME" ]; then
    EXP_ROOT=$EXP_ROOT_HOME/$EXP_NAME
else
    EXP_ROOT=$EXP_ROOT_FSX/$EXP_NAME
fi
EVAL_ROOT=$EXP_ROOT/evaluation
LOG_DIR=$EXP_ROOT/logs
CONFIG=$REPO/config_${EXP_NAME}_16k.json

MAX_STEPS=${MAX_STEPS:-200000}
JOB_PREFIX=${JOB_PREFIX:-hfg}

# Non-zero selects the encoder's learned N-d bottleneck output instead of the
# 512-d trunk; extract_spear_features.py refuses a bottleneck checkpoint run
# without it. Must agree with input_channels in $CONFIG - they are read by
# different stages (extract vs train) and nothing cross-checks them, so a
# mismatch surfaces as a Conv1d shape error hours into the chain.
BOTTLENECK_DIM=${BOTTLENECK_DIM:-0}

# Encoder family of $ENCODER_CKPT, forwarded to extract_spear_features.py
# --encoder-arch. It sets the TRUNK width, which is what FEATURE_DIM falls back
# to when there is no bottleneck; "default" reproduces every pre-existing
# experiment exactly. A new family must be added to spear_encoder._ARCHITECTURES
# and to this case together - known to one but not the other would either fail
# to build the model or mislabel the feature width.
ENCODER_ARCH=${ENCODER_ARCH:-default}

# TRAIN_EVAL_QOS overrides the QOS of the train_eval stage ONLY. Empty (default)
# keeps pipeline_train_eval.sh's own header, a100_genai_shared.
#
# Why a variable and not SBATCH_EXTRA: this pipeline is SELF-CHAINING -- each
# stage sbatches the next through submit_next() -- and SBATCH_EXTRA is read only
# by submit_pipeline.sh, for the FIRST stage, so it cannot reach train_eval.
# Anything that must survive the chain has to be in submit_next's --export list.
#
# Why set it: a100_genai_shared is PREEMPTIBLE and train_eval is the long stage
# (11h38m for the 361M lhfull arm). a100_dev is high priority and not
# preemptible, but capped at 16 GPU / 2 nodes per user, so it only helps when
# that budget is free. train_eval asks for 2 GPUs.
TRAIN_EVAL_QOS=${TRAIN_EVAL_QOS:-}

# ------------------------------------------------------------------- frontend
# Which encoder produces the features. "spear" is every pre-existing arm and its
# path below is unchanged, so this variable is a no-op for them.
#
# "wavlm" is a plain HuggingFace WavLM (extract_wavlm_features.py). It has no
# checkpoint to interrogate for a width and no --bottleneck-dim: the width is a
# property of the model directory, asserted in wavlm_encoder.__init__. So it
# BYPASSES the ENCODER_ARCH/BOTTLENECK_DIM arithmetic entirely rather than
# adding a fourth entry to it - those knobs describe the spear_gen family and
# would be silently misleading here.
#
# ENCODER_CKPT is then a DIRECTORY (the output of run/fetch_wavlm_base.sh), not
# a .pt file.
FRONTEND=${FRONTEND:-spear}
case "$FRONTEND" in
  spear|wavlm) ;;
  *) echo "FATAL: unknown FRONTEND=$FRONTEND (spear|wavlm)" >&2; exit 1 ;;
esac

# Transformer layer to dump, for FRONTEND=wavlm. 0 = pre-transformer state,
# 12 = last_hidden_state for a Base model. Ignored otherwise.
WAVLM_LAYER=${WAVLM_LAYER:-12}

if [[ $FRONTEND == wavlm ]]; then
  FEATURE_DIM=768
  FRAME_FORMULA=wavlm
else
case "$ENCODER_ARCH" in
  default) ARCH_TRUNK_DIM=512 ;;
  uni384)  ARCH_TRUNK_DIM=384 ;;
  c1024)   ARCH_TRUNK_DIM=1024 ;;
  *) echo "FATAL: unknown ENCODER_ARCH=$ENCODER_ARCH (default|uni384|c1024)" >&2; exit 1 ;;
esac
FEATURE_DIM=$(( BOTTLENECK_DIM > 0 ? BOTTLENECK_DIM : ARCH_TRUNK_DIM ))
FRAME_FORMULA=spear
fi

# ---------------------------------------------------------------- unit vocoder
# What the generator is conditioned on: the continuous representation, or the
# argmax of the encoder's 8 MVQ classification heads.
#
# NAMING IS THE MECHANISM. FEATURES_DIR, CONFIG and EXP_ROOT above all derive
# from EXP_NAME, so a token run is simply a DIFFERENT EXP_NAME - conventionally
# <base>_units (student-predicted) or <base>_units_oracle (teacher tokens). Do
# not try to reuse the base EXP_NAME and redirect FEATURES_DIR from here: that
# would point EXP_ROOT at the finished continuous run, whose g_00200000
# pipeline_train_eval.sh would find and skip training on, whose config.json
# train.py's build_env would overwrite, and whose 512-d vocoder would then be
# run over the token tree - a plausible wrong row rather than a crash. It would
# also collide the predicted and oracle arms in one directory.
EMIT=${EMIT:-features}
case "$EMIT" in
  features|tokens) ;;
  *) echo "FATAL: unknown EMIT=$EMIT (features|tokens)" >&2; exit 1 ;;
esac
# The token path derives MVQ ids from a spear_gen encoder's heads; there is no
# analogue for a plain WavLM, and the branches below would silently run the
# spear extractor against a wavlm EXP_NAME.
if [[ $FRONTEND != spear && $EMIT == tokens ]]; then
  echo "FATAL: EMIT=tokens is only supported for FRONTEND=spear" >&2; exit 1
fi

# predicted -> extract_mvq_tokens.py (student argmax of the SALMONN-2-trained
# heads); oracle -> the teacher's own MVQ indexes via export_teacher_tokens.py;
# quantizer -> encode the encoder's OWN representation with a quantizer fitted
# to it (train_mvq_on_features.py), which recovers R2 0.59 of the latent against
# 0.45 for the best possible direct-sum map from the SALMONN-2 tokens.
#
# The eval stage MUST branch on this: evaluating the oracle-trained vocoder on
# student tokens would be neither comparison, with the right shapes and dtypes
# so nothing downstream notices.
TOKEN_SOURCE=${TOKEN_SOURCE:-predicted}
case "$TOKEN_SOURCE" in
  predicted|oracle|quantizer) ;;
  *) echo "FATAL: unknown TOKEN_SOURCE=$TOKEN_SOURCE (predicted|oracle|quantizer)" >&2; exit 1 ;;
esac

# Required for TOKEN_SOURCE=quantizer.
QUANTIZER_PATH=${QUANTIZER_PATH:-}
if [[ $TOKEN_SOURCE == quantizer && -z $QUANTIZER_PATH ]]; then
  echo "FATAL: TOKEN_SOURCE=quantizer requires QUANTIZER_PATH" >&2; exit 1
fi

# The continuous tree the student tokens are derived from. Not derivable from
# EXP_NAME, which now names the token tree.
SOURCE_FEATURES_DIR=${SOURCE_FEATURES_DIR:-}

# Teacher codebook indexes, for TOKEN_SOURCE=oracle.
CB_DIR=${CB_DIR:-/genai/fsx-project/yangxiaoyu/codebook_indexes/salmonn2-8b-cb8-csz256}

if [[ $EMIT == tokens ]]; then
  # The on-disk width of a token tree is the codebook count, not the generator's
  # conv_pre width. Read it from the config so there is one authority.
  NUM_CODEBOOKS=$("$ENCODER_PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['unit_vocoder']['num_codebooks'])" "$CONFIG")
  CODEBOOK_SIZE=$("$ENCODER_PY" -c "import json,sys; print(max(json.load(open(sys.argv[1]))['unit_vocoder']['codebook_sizes']))" "$CONFIG")
  VERIFY_DIM=$NUM_CODEBOOKS
  VERIFY_DTYPE=I16
else
  NUM_CODEBOOKS=0
  CODEBOOK_SIZE=0
  VERIFY_DIM=$FEATURE_DIM
  VERIFY_DTYPE=BF16
fi

# Nodes to keep every stage of the chain off, comma-separated. A node with a
# wedged NFS mount does not fail a job - it hangs it at 0% GPU indefinitely and
# SLURM happily burns the whole time limit, so being able to blacklist one
# matters. Propagated through submit_next so it survives the hand-offs, unlike
# a one-off SBATCH_EXTRA.
EXCLUDE_NODES=${EXCLUDE_NODES:-}

# Training-time input augmentation: alpha ~ U(0, this) per utterance, scaled by
# the config's per-channel sigma. 0 disables, which is every pre-existing run.
NOISE_ALPHA_MAX=${NOISE_ALPHA_MAX:-0}

# ----------------------------------------------------- reuse existing features
# 1 = this arm reads a feature tree that is ALREADY on disk, so the smoke and
# train_eval stages must not run an extractor at all.
#
# WHY. Features are a function of the encoder and the audio only, so an arm that
# changes nothing but the VOCODER config (channel width, capacity) can point
# FEATURES_DIR at the existing tree - usually by symlinking the new EXP_NAME at
# the old one - and skip extraction entirely. That is not merely cheaper; it
# makes the two arms byte-identical on their input, which is the whole point of
# a controlled vocoder comparison.
#
# It is also the ONLY way to drive a librispeech_wavcube arm through this
# pipeline. WavCube predates it and has no FRONTEND here (see the case above);
# its extractor lives in extract_wavcube_features.py with a different CLI and a
# different conda env. Its tree, however, is complete - train, dev and test - so
# with extraction skipped every remaining stage is encoder-agnostic.
#
# The width gate that extraction would have provided is replaced, not dropped:
# pipeline_smoke.sh reads the channel count off a real feature file and compares
# it to the config's input_channels. That check is strictly better here, since
# it tests the bytes the trainer will actually read rather than what an
# extractor promised to write.
SKIP_EXTRACT=${SKIP_EXTRACT:-0}
case "$SKIP_EXTRACT" in
  0|1) ;;
  *) echo "FATAL: SKIP_EXTRACT must be 0 or 1, got '$SKIP_EXTRACT'" >&2; exit 1 ;;
esac

# ----------------------------------------------------------- train-only mode
# 1 = pipeline_train_eval.sh stops after the generator reaches MAX_STEPS and
# does NOT run test extraction, synthesis, UTMOS/SIM/WER, or dispatch the metrics
# job. Opt-in, default 0, so every pre-existing arm is unaffected.
#
# Why it exists: the eval half of train_eval writes test features into
# FEATURES_DIR, and extract_spear_features.py names its temp file
# "<path>.tmp-$(os.getpid())" -- PID only. Two arms sharing a feature tree from
# different NODES can therefore hold the same PID, write the same temp path on
# fsx concurrently and os.replace a corrupt safetensors into place. Deferring the
# eval removes the window entirely when a sibling arm is training at the same
# time. Re-run the same arm later WITHOUT this flag to score it: the train stage
# skips itself once g_<MAX_STEPS> exists, so it lands straight in the eval half.
TRAIN_ONLY=${TRAIN_ONLY:-0}
case "$TRAIN_ONLY" in
  0|1) ;;
  *) echo "FATAL: TRAIN_ONLY must be 0 or 1, got '$TRAIN_ONLY'" >&2; exit 1 ;;
esac

# assert_features_present <split> [<split> ...]
# Used by the SKIP_EXTRACT paths in place of the extract+verify they replace: a
# missing or empty split must fail here, in seconds, rather than as an empty
# DataLoader or a synthesis stage that writes zero wavs and still exits 0.
assert_features_present() {
  local split n
  for split in "$@"; do
    [[ -d $FEATURES_DIR/$split ]] || {
      echo "FATAL: SKIP_EXTRACT=1 but $FEATURES_DIR/$split does not exist" >&2; return 1; }
    # -L: a split may legitimately be a SYMLINK to another arm's tree (sharing
    # read-only test features between a base arm and its _big capacity variant,
    # so both are scored on byte-identical inputs). Without -L, find reports the
    # symlink itself, never matches *.safetensors, and this reports an empty
    # split for a tree that is fully populated. No effect on real directories.
    n=$(find -L "$FEATURES_DIR/$split" -name '*.safetensors' -print -quit 2>/dev/null | wc -l)
    (( n >= 1 )) || {
      echo "FATAL: SKIP_EXTRACT=1 but $FEATURES_DIR/$split holds no .safetensors" >&2; return 1; }
    echo "features present: $split"
  done
}

# STOI needs pystoi, which is installed in moss-audio; the s3prl env also has it
# (verified to agree to 5e-16), so this is the escape hatch if moss-audio breaks.
STOI_PY=${STOI_PY:-$MOSS_PY}

# SIM (WavCube Table 1's speaker similarity) is implemented in the sibling
# unified_encoder checkout and invoked by path rather than copied. Its
# correctness rests on a 25-element hidden-state hook ordering that a cosine
# sanity check cannot detect, so a second copy that drifted would be silently
# wrong. SIM is optional everywhere: if the checkout is absent the pipeline
# skips it rather than failing.
SPEAR_GEN_TTS=${SPEAR_GEN_TTS:-/storage/home/yangxiaoyu/workspace/unified_encoder/spear_gen_tts}
SIM_SCRIPT=$SPEAR_GEN_TTS/evaluate_sim.py

have_sim() { [[ -f "$SIM_SCRIPT" ]]; }

# WHICH SPEAKER EMBEDDER. `ecapa` (the default) is UniSpeech WavLM-large +
# ECAPA-TDNN, 256-d -- the F5-TTS / Seed-TTS protocol, and the only one whose
# cosines are comparable with WavCube's reported 0.678, so it is what RESULTS.md
# and collect_results.py's SIM column mean. `wavlm-base-plus-sv` is HF
# microsoft/wavlm-base-plus-sv, a 512-d x-vector whose cosines sit on a
# DIFFERENT SCALE (same-speaker threshold 0.86); useful as an independent second
# opinion, never as a substitute in the same column.
#
# SIM_TAG keeps the two apart on disk. It is EMPTY for ecapa on purpose: every
# `<subset>_sim.jsonl` already written was produced by that embedder, and
# retagging would orphan them and re-run ~40 experiments' worth of scoring.
export SIM_EMBEDDER=${SIM_EMBEDDER:-ecapa}
case "$SIM_EMBEDDER" in
  ecapa)              SIM_TAG="" ;;
  wavlm-base-plus-sv) SIM_TAG="_wavlmsv" ;;
  *) echo "FATAL: SIM_EMBEDDER=$SIM_EMBEDDER is not one of ecapa, wavlm-base-plus-sv" >&2
     exit 1 ;;
esac

# Fetch the embedder's weights ONCE before forking the two per-subset workers;
# concurrent downloads onto the same cache race. Both backends resolve through
# the same registry entry point, so this does not need to know which is active.
sim_prefetch() {
  "$MOSS_PY" - "$SPEAR_GEN_TTS" "$SIM_EMBEDDER" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
from wavlm_sv import ensure_embedder
print("SIM embedder {}: {}".format(sys.argv[2], ensure_embedder(sys.argv[2])), flush=True)
PY
}

# setup_evaluation_tools.sh only ever builds ViSQOL into librispeech_spear_cb256;
# every other experiment reuses that build through a symlink.
VISQOL_SRC=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/evaluation/tools

link_visqol_tools() {
  mkdir -p "$EVAL_ROOT"
  [[ -e "$EVAL_ROOT/tools" ]] || ln -sfn "$VISQOL_SRC" "$EVAL_ROOT/tools"
}

# submit_next <script> [extra sbatch args...]
#
# Hands off to the next stage. a100_genai_interns_high caps submitted jobs at 10
# per user, so a hand-off can legitimately fail for a while; retry rather than
# breaking the chain silently. Job id goes to stdout, progress to stderr.
submit_next() {
  local script=$1; shift
  local stage jid attempt
  stage=$(basename "$script" .sh); stage=${stage#pipeline_}
  mkdir -p "$LOG_DIR"
  local exclude_args=()
  [[ -n $EXCLUDE_NODES ]] && exclude_args=(--exclude="$EXCLUDE_NODES")
  # Per-stage QOS override; train_eval only, and only when set.
  local qos_args=()
  if [[ $stage == train_eval && -n ${TRAIN_EVAL_QOS:-} ]]; then
    qos_args=(-q "$TRAIN_EVAL_QOS")
    echo "submit_next: routing train_eval to QOS $TRAIN_EVAL_QOS" >&2
  fi
  for attempt in $(seq 1 "${SUBMIT_RETRIES:-60}"); do
    if jid=$(sbatch --parsable \
        --export=ALL,EXP_NAME="$EXP_NAME",ENCODER_CKPT="$ENCODER_CKPT",MAX_STEPS="$MAX_STEPS",JOB_PREFIX="$JOB_PREFIX",EXCLUDE_NODES="$EXCLUDE_NODES",BOTTLENECK_DIM="$BOTTLENECK_DIM",ENCODER_ARCH="$ENCODER_ARCH",FRONTEND="$FRONTEND",WAVLM_LAYER="$WAVLM_LAYER",EXP_ROOT_BASE="${EXP_ROOT_BASE:-}",TRAIN_EVAL_QOS="$TRAIN_EVAL_QOS",NOISE_ALPHA_MAX="$NOISE_ALPHA_MAX",EMIT="$EMIT",TOKEN_SOURCE="$TOKEN_SOURCE",SOURCE_FEATURES_DIR="$SOURCE_FEATURES_DIR",CB_DIR="$CB_DIR",QUANTIZER_PATH="$QUANTIZER_PATH",SKIP_EXTRACT="$SKIP_EXTRACT",TRAIN_ONLY="$TRAIN_ONLY",SIM_EMBEDDER="$SIM_EMBEDDER" \
        -J "${JOB_PREFIX}_${stage}" \
        -o "$LOG_DIR/%x_%j.log" \
        "${exclude_args[@]}" "${qos_args[@]}" \
        "$@" "$REPO/run/$(basename "$script")" 2>&1 | tail -1) \
       && [[ $jid =~ ^[0-9]+$ ]]; then
      echo "submitted $stage as $jid" >&2
      echo "$jid"
      return 0
    fi
    echo "submit of $stage failed (attempt $attempt): $jid" >&2
    sleep "${SUBMIT_RETRY_SLEEP:-60}"
  done
  echo "FATAL: could not submit $stage after ${SUBMIT_RETRIES:-60} attempts" >&2
  return 1
}

# wait_for_file <path> <timeout_seconds> - block until a file appears.
# Used by the metrics stage to sync with WER, which runs concurrently on the GPU
# job. Without this the aggregation would silently omit WER (see pipeline_metrics.sh).
wait_for_file() {
  local path=$1 timeout=$2 waited=0
  while [[ ! -f "$path" ]]; do
    if (( waited >= timeout )); then
      echo "FATAL: $path did not appear after ${waited}s" >&2
      return 1
    fi
    sleep 30
    waited=$(( waited + 30 ))
  done
  echo "found $path after ${waited}s" >&2
}
