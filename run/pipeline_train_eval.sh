#!/usr/bin/env bash
#SBATCH -A genai_interns
# a100_genai_interns_high is chronically saturated by the encoder runs (eight
# 8-GPU jobs = the whole 64-GPU MaxTRESPerUser cap), so a 2-GPU vocoder sits
# PENDING behind them indefinitely. This job is genuinely preemptible: it writes
# a paired g_/do_ checkpoint every --checkpoint_interval steps with optimizer,
# scheduler, epoch and batch index, and scan_paired_checkpoints resumes from the
# newest complete pair, so a preemption costs at most one interval (~15 min at
# the measured 0.183 s/batch). That is exactly what a100_genai_shared is for.
# Override with `sbatch -q a100_genai_interns_high` when the cap is free.
#SBATCH -q a100_genai_shared
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --requeue
#SBATCH -J hfg_train_eval
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# Combined training + GPU evaluation. Holding one allocation across train ->
# synthesis -> WER removes three queue waits and three submit-slot claims, which
# in practice cost more wall-clock than the compute itself.
#
# PESQ/STOI/ViSQOL are CPU-bound (~1.5 h) and are dispatched to the cpu partition
# as soon as synthesis has produced audio, so they overlap UTMOS/SIM/WER instead
# of following them - and so this job's two A100s are released without waiting on
# CPU work.

set -euo pipefail

# Compute nodes inherit an unreachable proxy; drop it so torch.hub / HF fetches work.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

source /storage/home/yangxiaoyu/workspace/hifi-gan/run/pipeline_common.sh

VOCODER_CKPT=$EXP_ROOT/checkpoints/g_$(printf '%08d' "$MAX_STEPS")
export TORCH_HOME=/genai/fsx-project/yangxiaoyu/cache/torch
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface
WHISPER_MODEL=openai/whisper-large-v3

mkdir -p "$EXP_ROOT/checkpoints" "$LOG_DIR" "$EVAL_ROOT/generated" "$EVAL_ROOT/metrics" "$HF_HOME"
link_visqol_tools
cd "$REPO"

echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none} exp=$EXP_NAME"
"$ENCODER_PY" -c "import torch; print(torch.__version__, torch.cuda.device_count(), 'GPUs')"

# Fail in seconds rather than after ~10 h of training. The oracle arm's eval
# needs TEACHER tokens for the test sets, which do not ship with the encoder's
# codebook_indexes set and have to be generated first (see
# unified_encoder/run/collect_embeddings/sbatch_salmonn2_extract_librispeech.sh).
if [[ $EMIT == tokens && $TOKEN_SOURCE == oracle ]]; then
  for teacher in librispeech-test-clean librispeech-test-other \
                 librispeech-dev-clean-full librispeech-dev-other-full; do
    [[ -f "$CB_DIR/${teacher}_with_cb.jsonl.gz" ]] || {
      echo "FATAL: $CB_DIR/${teacher}_with_cb.jsonl.gz missing; the oracle arm" >&2
      echo "       needs it. Run unified_encoder/run/collect_embeddings/" >&2
      echo "       sbatch_salmonn2_extract_eval_sets.sh first." >&2
      exit 1
    }
  done
fi

# ---------------------------------------------------------------- train
# Skip if the target checkpoint already exists, so a resubmit after a failure in
# a later stage resumes instead of retraining for 10 h.
if [[ -f "$VOCODER_CKPT" ]]; then
  echo "=== train: $VOCODER_CKPT exists, skipping ==="
else
  echo "=== train: $(date) ==="
  "$ENCODER_PY" train.py \
    --config "$CONFIG" \
    --input_training_manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
    --input_validation_manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
    --audio_root "$AUDIO_ROOT" \
    --input_features_dir "$FEATURES_DIR" \
    --validation_num_files 200 \
    --validation_seed 1234 \
    --checkpoint_path "$EXP_ROOT/checkpoints" \
    --training_epochs 20 \
    --max_steps "$MAX_STEPS" \
    --stdout_interval 50 \
    --summary_interval 100 \
    --checkpoint_interval 5000 \
    --validation_interval 5000 \
    --keep_last_k 5 \
    --milestone_interval 50000 \
    --noise_alpha_max "$NOISE_ALPHA_MAX"
fi
[[ -f "$VOCODER_CKPT" ]] || { echo "FATAL: $VOCODER_CKPT missing after training" >&2; exit 1; }

# ------------------------------------------------------------- train-only stop
# See TRAIN_ONLY in pipeline_common.sh. Everything below this point writes into
# FEATURES_DIR or EVAL_ROOT; stopping here leaves the trained generator and
# nothing else, which is what a shared feature tree needs while a sibling arm is
# still running. Re-running this stage later without TRAIN_ONLY resumes at the
# eval half, because the train block above skips itself once $VOCODER_CKPT exists.
if [[ $TRAIN_ONLY == 1 ]]; then
  echo "=== TRAIN_ONLY=1: generator complete at $VOCODER_CKPT"
  echo "    skipping test extraction, synthesis, UTMOS/SIM/WER and metrics dispatch"
  echo "    score later with: TRAIN_ONLY=0 ... ./run/submit_pipeline.sh $EXP_NAME <ckpt> train_eval"
  echo "GPU stages complete date=$(date)"
  exit 0
fi

# ------------------------------------------------- test features + synthesis
echo "=== test feature extraction: $(date) ==="
if [[ $SKIP_EXTRACT == 1 ]]; then
  # The test features already exist and are the ones the baseline arm was
  # scored on, which is the point -- see pipeline_common.sh. Assert rather than
  # extract: a missing split here would otherwise surface as a synthesis stage
  # that writes zero wavs and still exits 0.
  echo "extraction skipped: reusing $FEATURES_DIR"
  assert_features_present test-clean test-other
elif [[ $EMIT == tokens ]]; then
  # Branch on TOKEN_SOURCE, not just EMIT. Running the student extractor here
  # for the oracle arm would evaluate the teacher-trained vocoder on
  # student-predicted tokens: neither comparison (2) nor (3), with the right
  # shapes and dtypes so nothing downstream would flag it.
  if [[ $TOKEN_SOURCE == oracle ]]; then
    "$ENCODER_PY" export_teacher_tokens.py \
      --teacher-manifest "$CB_DIR/librispeech-test-clean_with_cb.jsonl.gz" \
      --teacher-manifest "$CB_DIR/librispeech-test-other_with_cb.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" \
      --reference-features-dir "$SOURCE_FEATURES_DIR" \
      --output-dir "$FEATURES_DIR"
  else
    : "${SOURCE_FEATURES_DIR:?SOURCE_FEATURES_DIR must point at the continuous tree}"
    TOKENIZER_ARGS=(--tokenizer head)
    [[ $TOKEN_SOURCE == quantizer ]] && TOKENIZER_ARGS=(--tokenizer quantizer --quantizer-path "$QUANTIZER_PATH")
    for subset in test-clean test-other; do
      "$ENCODER_PY" extract_mvq_tokens.py \
        --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
        "${TOKENIZER_ARGS[@]}" \
        --mode from-features --source-features-dir "$SOURCE_FEATURES_DIR" \
        --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
        --audio-root "$AUDIO_ROOT" --output-dir "$FEATURES_DIR" \
        --num-workers 16 --device cpu
    done
  fi

  "$ENCODER_PY" verify_spear_features.py \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-clean.jsonl.gz" \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-other.jsonl.gz" \
    --audio-root "$AUDIO_ROOT" --features-dir "$FEATURES_DIR" \
    --input-channels "$VERIFY_DIM" --expect-dtype "$VERIFY_DTYPE" \
    --codebook-size "$CODEBOOK_SIZE" --num-workers 16
elif [[ $FRONTEND == wavlm ]]; then
CUDA_VISIBLE_DEVICES=0 "$ENCODER_PY" extract_wavlm_features.py \
  --wavlm-dir "$ENCODER_CKPT" --layer "$WAVLM_LAYER" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-clean.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$FEATURES_DIR" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-duration 300 --num-workers 8 --device cuda &
clean_extract=$!
CUDA_VISIBLE_DEVICES=1 "$ENCODER_PY" extract_wavlm_features.py \
  --wavlm-dir "$ENCODER_CKPT" --layer "$WAVLM_LAYER" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$FEATURES_DIR" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-duration 300 --num-workers 8 --device cuda &
other_extract=$!
wait "$clean_extract"
wait "$other_extract"

"$ENCODER_PY" verify_spear_features.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-clean.jsonl.gz" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --features-dir "$FEATURES_DIR" \
  --input-channels "$FEATURE_DIM" --frame-formula "$FRAME_FORMULA" \
  --num-workers 16 --check-finite
else
CUDA_VISIBLE_DEVICES=0 "$ENCODER_PY" extract_spear_features.py \
  --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-clean.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$FEATURES_DIR" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-duration 300 --num-workers 8 \
  --bottleneck-dim "$BOTTLENECK_DIM" --encoder-arch "$ENCODER_ARCH" --device cuda &
clean_extract=$!
CUDA_VISIBLE_DEVICES=1 "$ENCODER_PY" extract_spear_features.py \
  --checkpoint "$ENCODER_CKPT" --encoder-repo "$ENCODER_REPO" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --output-dir "$FEATURES_DIR" \
  --output-format safetensors --storage-dtype bfloat16 \
  --inference-dtype bfloat16 --max-duration 300 --num-workers 8 \
  --bottleneck-dim "$BOTTLENECK_DIM" --encoder-arch "$ENCODER_ARCH" --device cuda &
other_extract=$!
wait "$clean_extract"
wait "$other_extract"

"$ENCODER_PY" verify_spear_features.py \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-clean.jsonl.gz" \
  --input-manifest "$MANIFEST_ROOT/librispeech_cuts_test-other.jsonl.gz" \
  --audio-root "$AUDIO_ROOT" --features-dir "$FEATURES_DIR" \
  --input-channels "$FEATURE_DIM" --frame-formula "$FRAME_FORMULA" \
  --num-workers 16 --check-finite
fi

echo "=== synthesis: $(date) ==="
CUDA_VISIBLE_DEVICES=0 "$ENCODER_PY" inference_spear.py \
  --checkpoint-file "$VOCODER_CKPT" \
  --input-features-dir "$FEATURES_DIR/test-clean" \
  --output-dir "$EVAL_ROOT/generated/test-clean" --device cuda --skip-existing &
clean_synthesis=$!
CUDA_VISIBLE_DEVICES=1 "$ENCODER_PY" inference_spear.py \
  --checkpoint-file "$VOCODER_CKPT" \
  --input-features-dir "$FEATURES_DIR/test-other" \
  --output-dir "$EVAL_ROOT/generated/test-other" --device cuda --skip-existing &
other_synthesis=$!
wait "$clean_synthesis"
wait "$other_synthesis"

# ------------------------------------------------- dispatch CPU metrics
# Audio exists now, so PESQ/ViSQOL can start and run alongside UTMOS/WER below.
# It waits for the WER summaries before aggregating. The stage is CPU work but no
# longer runs on the cpu partition - see the QOS rationale in pipeline_metrics.sh.
#
# IDEMPOTENT ON REQUEUE -- do not remove this guard. The dispatch sits MID-SCRIPT
# (UTMOS and WER still run below), so a preemption after this line and before the
# script exits makes the REQUEUED run reach here a second time and submit a
# DUPLICATE metrics job. Training resumes from its last checkpoint, so on the
# second pass the script races through to here in a couple of minutes.
#
# Observed 2026-08-25 on lam01_pclean00: train_eval was requeued, dispatched
# metrics at 16:57 and again at 17:42, leaving jobs 410728 and 410824 both alive
# and writing the same evaluation/metrics/ directory. The NUMBERS were fine --
# same final checkpoint, deterministic scorers -- but a node was wasted for
# hours, and it is only luck that two writers to one directory did not collide.
#
# The guard is a name check: submit_next names the job "${JOB_PREFIX}_metrics",
# and this script runs as "${JOB_PREFIX}_train_eval", so there is no self-match.
existing_metrics=$(squeue -u "${USER:-$(whoami)}" -h -o "%i %j" 2>/dev/null \
                     | awk -v n="${JOB_PREFIX}_metrics" '$2 == n {print $1; exit}')
if [[ -n $existing_metrics ]]; then
  echo "=== metrics job ${JOB_PREFIX}_metrics is already queued/running as ${existing_metrics}"
  echo "    this run was requeued -- NOT dispatching a duplicate"
  metrics_job=$existing_metrics
else
  echo "=== dispatching PESQ/ViSQOL metrics job: $(date) ==="
  metrics_job=$(submit_next pipeline_metrics.sh) || {
    echo "WARNING: metrics dispatch failed; run pipeline_metrics.sh manually" >&2
    metrics_job=none
  }
fi
echo "metrics job: $metrics_job"

# ---------------------------------------------------------------- UTMOS
# Prefetch once so the two workers don't race on the shared torch.hub cache.
echo "=== UTMOS: $(date) ==="
"$MOSS_PY" -c "import torch; torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True); print('prefetched UTMOS', flush=True)"

for dev_subset in "0 test-clean" "1 test-other"; do
  set -- $dev_subset
  CUDA_VISIBLE_DEVICES=$1 "$MOSS_PY" evaluate_utmos.py \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_$2.jsonl.gz" \
    --audio-root "$AUDIO_ROOT" --generated-dir "$EVAL_ROOT/generated" \
    --output-jsonl "$EVAL_ROOT/metrics/$2_utmos.jsonl" \
    --output-summary "$EVAL_ROOT/metrics/$2_utmos_summary.json" \
    --device cuda &
done
wait

# ---------------------------------------------------------------- SIM
# WavCube Table 1's speaker similarity: cosine of WavLM-large/ECAPA-TDNN 256-d
# embeddings against the SAME utterance's original recording. No --reference-dir
# / --reference-map / --mismatch-control -- that exact combination is Table 1;
# --reference-map would give the cross-sentence SIM-o of their TTS table instead.
#
# SIM_EMBEDDER (see pipeline_common.sh) switches the embedder; the default
# `ecapa` is what the published comparison needs, and the alternative writes to
# SIM_TAG-suffixed files so the two scales never share a JSONL.
#
# ORDERING IS LOAD-BEARING: this must stay BEFORE WER. pipeline_metrics.sh uses
# the WER summaries as its sync barrier, so SIM-before-WER makes "WER present"
# imply "SIM present" for free. Moving it after WER would let the metrics job
# aggregate without SIM.
if have_sim; then
  echo "=== SIM ($SIM_EMBEDDER): $(date) ==="
  # Prefetch once: the two workers below would otherwise race on one local_dir.
  sim_prefetch
  for dev_subset in "0 test-clean" "1 test-other"; do
    set -- $dev_subset
    CUDA_VISIBLE_DEVICES=$1 "$MOSS_PY" "$SIM_SCRIPT" \
      --input-manifest "$MANIFEST_ROOT/librispeech_cuts_$2.jsonl.gz" \
      --audio-root "$AUDIO_ROOT" --generated-dir "$EVAL_ROOT/generated" \
      --generated-suffix _resynthesized \
      --embedder "$SIM_EMBEDDER" \
      --max-seconds 0 \
      --output-jsonl "$EVAL_ROOT/metrics/$2_sim${SIM_TAG}.jsonl" \
      --output-summary "$EVAL_ROOT/metrics/$2_sim${SIM_TAG}_summary.json" \
      --device cuda &
  done
  wait
else
  echo "WARNING: $SIM_SCRIPT absent; skipping SIM" >&2
fi

# ---------------------------------------------------------------- WER
echo "=== WER: $(date) ==="
"$MOSS_PY" - "$WHISPER_MODEL" <<'PY'
import sys
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
model = sys.argv[1]
AutoProcessor.from_pretrained(model)
AutoModelForSpeechSeq2Seq.from_pretrained(model)
print("prefetched", model, flush=True)
PY

for dev_subset in "0 test-clean" "1 test-other"; do
  set -- $dev_subset
  CUDA_VISIBLE_DEVICES=$1 "$MOSS_PY" evaluate_wer.py \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_$2.jsonl.gz" \
    --audio-root "$AUDIO_ROOT" --generated-dir "$EVAL_ROOT/generated" \
    --model "$WHISPER_MODEL" \
    --output-jsonl "$EVAL_ROOT/metrics/$2_wer.jsonl" \
    --output-summary "$EVAL_ROOT/metrics/$2_wer_summary.json" \
    --device cuda &
done
wait

echo "=== WER summaries ==="
for subset in test-clean test-other; do
  "$MOSS_PY" -c "import json,sys; d=json.load(open(sys.argv[1])); print('$subset corpus WER: {:.4f} ({} utts, {} errors)'.format(d['corpus_wer'], d['utterances'], d['errors']))" \
    "$EVAL_ROOT/metrics/${subset}_wer_summary.json"
done

echo "GPU stages complete date=$(date); metrics job $metrics_job finishes aggregation"
