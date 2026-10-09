#!/usr/bin/env bash
#SBATCH -A genai_interns
# CPU-only work (PESQ, STOI, the ViSQOL binary) that nonetheless requests 2 GPUs,
# which is deliberate and worth explaining.
#
# NOT cpu_lowest: priority 10, GrpTRES cpu=192 shared across ALL users, and a cpu
# partition of 4 nodes with 2 usually draining. Job 397598 sat PENDING(Priority)
# there with nothing left to compute but ViSQOL.
#
# NOT a100_dev (which pipeline_verify.sh uses, and which does accept 0-GPU jobs):
# that QOS has a node=2 cap counting all your jobs in it, and THIS stage is long -
# it sleeps up to WER_WAIT_SECONDS waiting on the GPU job's WER summaries (~1.5 h
# in practice) and then runs single-threaded ViSQOL over ~5.6k pairs (~2.5 h). Two
# concurrent metrics jobs would hold both a100_dev slots for ~4 h and stall every
# downstream verify.
#
# NOT a100_genai_interns_high either, as of 2026-08-23. That was the previous
# choice, for its priority 100 and absent node cap, accepting that MinTRESPerJob=2
# leaves two A100s idle for the duration. What it overlooks is MaxSubmitJobsPU=10:
# that cap counts QUEUED jobs, not GPUs, so with three joint-vocoder evals plus an
# ASR fine-tune plus four mvq runs in flight, interns_high hit 10/10 and BOTH
# metrics stages failed to submit. submit_next retries 60x60 s and then gives up,
# and the retry loop sits BEFORE the UTMOS/SIM/WER block in pipeline_train_eval.sh,
# so a full-capacity interns_high does not merely delay metrics - it blocks the GPU
# job from doing anything for up to an hour.
#
# a100_genai_shared has its own separate 10-job cap, 256 GPUs, and satisfies the
# same MinTRESPerJob=2. Its cost is priority 5 and PreemptMode=cluster: this job
# CAN be requeued. That is tolerable because every stage rewrites its outputs from
# scratch and the aggregate step re-reads the summaries, so a preempted run loses
# time, not correctness. Revisit if shared gets busy - at the time of writing it
# had 33 running against a 256-GPU allowance.
#
# The real fix for the idle GPUs remains parallelising ViSQOL over the 32 cores,
# which would cut the hold from hours to minutes and let this move to CPU entirely.
#SBATCH -q a100_genai_shared
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=32
# 16G, not 80G. Measured peak RSS over a full test-clean + test-other pass
# (job 373746, 5559 pairs) is 5.6G - each worker only ever holds a pair of
# ~10 s 16 kHz buffers. Originally forced by cpu_lowest's GrpTRES mem=384G shared
# cap (job 374763 sat PENDING(QOSGrpMemLimit) with a 19 h estimate against 26G
# free). That cap no longer applies here, but a small ask still backfills sooner.
#SBATCH --mem=16G
# 8 h, not 24 h: worst case is WER_WAIT_SECONDS (3 h) plus ViSQOL on both splits
# (~3 h). A 24 h request is effectively unbackfillable and pins 2 GPUs if it hangs.
#SBATCH --time=8:00:00
#SBATCH -J hfg_metrics
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# PESQ + ViSQOL + aggregation. Dispatched by pipeline_train_eval.sh the moment
# synthesis finishes, so this runs concurrently with UTMOS/WER on the GPU job.

set -euo pipefail
source /storage/home/yangxiaoyu/workspace/hifi-gan/run/pipeline_common.sh

link_visqol_tools
VISQOL_ROOT=$EVAL_ROOT/tools/visqol
VISQOL=$EVAL_ROOT/tools/bin/visqol
WER_WAIT_SECONDS=${WER_WAIT_SECONDS:-10800}

cd "$REPO"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none} exp=$EXP_NAME"

for subset in test-clean test-other; do
  echo "=== PESQ $subset: $(date) ==="
  "$MOSS_PY" evaluate_pesq.py \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
    --audio-root "$AUDIO_ROOT" --generated-dir "$EVAL_ROOT/generated" \
    --reference-dir "$EVAL_ROOT/references" \
    --output-jsonl "$EVAL_ROOT/metrics/${subset}_pesq.jsonl" \
    --output-summary "$EVAL_ROOT/metrics/${subset}_pesq_summary.json" \
    --visqol-pairs-csv "$EVAL_ROOT/metrics/${subset}_visqol_pairs.csv" \
    --config "$CONFIG" \
    --num-workers 32

  echo "=== STOI $subset: $(date) ==="
  # ~15 s per subset, so this does not perturb the concurrency design. Scores
  # against the same offset-aligned reference PESQ uses (see evaluate_stoi.py);
  # --also-unaligned additionally records WavCube's no-offset convention for
  # comparison, and is a no-op when the offset is 0.
  OMP_NUM_THREADS=1 "$STOI_PY" evaluate_stoi.py \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
    --audio-root "$AUDIO_ROOT" --generated-dir "$EVAL_ROOT/generated" \
    --output-jsonl "$EVAL_ROOT/metrics/${subset}_stoi.jsonl" \
    --output-summary "$EVAL_ROOT/metrics/${subset}_stoi_summary.json" \
    --config "$CONFIG" --also-unaligned --num-workers 32

  echo "=== ViSQOL $subset: $(date) ==="
  (
    cd "$VISQOL_ROOT"
    "$VISQOL" \
      --batch_input_csv "$EVAL_ROOT/metrics/${subset}_visqol_pairs.csv" \
      --results_csv "$EVAL_ROOT/metrics/${subset}_visqol.csv" \
      --use_speech_mode
  )
done

# WER runs concurrently on the GPU job. Block until its summaries land: the old
# per-stage script treated a missing WER summary as optional, which under
# concurrency would silently publish a row with no WER instead of failing.
for subset in test-clean test-other; do
  wait_for_file "$EVAL_ROOT/metrics/${subset}_wer_summary.json" "$WER_WAIT_SECONDS"
done

for subset in test-clean test-other; do
  echo "=== aggregate $subset: $(date) ==="
  # SIM runs on the GPU job before WER, so a present WER summary implies a
  # present SIM summary -- but SIM is skippable, so degrade rather than fail.
  # SIM_TAG tracks SIM_EMBEDDER (empty for the default ecapa), so this picks up
  # whichever embedder the train_eval job actually ran; aggregate_evaluation.py
  # records which one it was under `sim_embedder`.
  sim_args=()
  sim_summary="$EVAL_ROOT/metrics/${subset}_sim${SIM_TAG}_summary.json"
  if [[ -f "$sim_summary" ]]; then
    sim_args=(--sim-summary "$sim_summary")
  else
    echo "WARNING: $sim_summary missing; aggregating without SIM" >&2
  fi
  "$MOSS_PY" aggregate_evaluation.py --name "$subset" \
    --pesq-summary "$EVAL_ROOT/metrics/${subset}_pesq_summary.json" \
    --utmos-summary "$EVAL_ROOT/metrics/${subset}_utmos_summary.json" \
    --visqol-csv "$EVAL_ROOT/metrics/${subset}_visqol.csv" \
    --wer-summary "$EVAL_ROOT/metrics/${subset}_wer_summary.json" \
    --stoi-summary "$EVAL_ROOT/metrics/${subset}_stoi_summary.json" \
    "${sim_args[@]}" \
    --output "$EVAL_ROOT/metrics/${subset}_summary.json"
done

echo "complete date=$(date)"
