#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=48:00:00
#SBATCH -J hfg_stepsweep
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log

# Does HiFi-GAN training length matter PERCEPTUALLY, or only in validation mel L1?
#
# The dense val_mel_error curves say the vocoder is ~79% converged by 50k and
# that run-ordering is fixed by then (Spearman 0.993 vs 200k). Mel L1 is a
# reconstruction metric though, and a GAN's adversarial + feature-matching terms
# are not captured by it, so the ranking claim does not automatically transfer to
# PESQ/UTMOS/ViSQOL/SIM/WER. The only existing multi-step perceptual data is the
# JOINT 90k/95k/100k triple, where the 95k PESQ dip (0.117) is 5x the 90k->100k
# change (0.022) -- i.e. entirely consistent with noise and settling nothing.
#
# This scores the SAME two arms at four vocoder steps on the full test sets.
#
#   librispeech_salmonn2_06b_resid_b05_200k  resid b=0.5, encoder iter-200000-avg-2
#   librispeech_salmonn2_06b_lam05_pclean01  no resid, recon lam=0.5, encoder iter-100000-avg-2
#
# WHY 200k IS RECOMPUTED RATHER THAN READ FROM evaluation/metrics. Those summaries
# already exist and came from this same pipeline on this same g_00200000. But the
# effect under test is a few hundredths of PESQ, the same size as the JOINT dip,
# and the existing numbers were produced weeks earlier against whatever
# torch.hub / HF revisions were current then. A drifted UTMOS or Whisper build
# would land entirely inside the effect. Four points measured in one job on one
# node are comparable to each other; three fresh plus one archived are not.
#
# DISK. Each (run, step) writes ~1.4 GB of generated wavs per subset plus a
# similar volume of PESQ reference/degraded scratch. Left in place that is ~45 GB
# across the sweep, on a filesystem that is already the reason this
# investigation started. Audio is therefore deleted after each step is scored
# and aggregated; metrics/ is what survives. Set KEEP_AUDIO=1 to retain it.

set -euo pipefail

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
ENCODER_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
EXPROOT=/storage/home/yangxiaoyu/experiments/hifi-gan
EXPROOT_FSX=/genai/fsx-project/yangxiaoyu/experiments/hifi-gan
FEATROOT=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan
SPEAR_GEN_TTS=/storage/home/yangxiaoyu/workspace/unified_encoder/spear_gen_tts
SIM_SCRIPT=$SPEAR_GEN_TTS/evaluate_sim.py
VISQOL_SRC=$EXPROOT/librispeech_spear_cb256/evaluation/tools
WHISPER_MODEL=openai/whisper-large-v3

export TORCH_HOME=/genai/fsx-project/yangxiaoyu/cache/torch
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface

RUNS=${RUNS:-"librispeech_salmonn2_06b_resid_b05_200k librispeech_salmonn2_06b_lam05_pclean01"}
STEPS=${STEPS:-"50000 100000 150000 200000"}
SUBSETS=${SUBSETS:-"test-clean test-other"}
KEEP_AUDIO=${KEEP_AUDIO:-0}

cd "$REPO"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
echo "runs=$RUNS"
echo "steps=$STEPS"
"$ENCODER_PY" -c "import torch; print('torch', torch.__version__, torch.cuda.device_count(), 'GPUs')"

# Prefetch the three downloaded models ONCE for the whole sweep. Two workers
# racing on a cold shared cache is the documented failure in pipeline_train_eval.sh.
"$MOSS_PY" -c "import torch; torch.hub.load('tarepan/SpeechMOS:v1.2.0', 'utmos22_strong', trust_repo=True); print('prefetched UTMOS', flush=True)"
[[ -f $SIM_SCRIPT ]] && "$MOSS_PY" -c "import sys; sys.path.insert(0, '$SPEAR_GEN_TTS'); \
from wavlm_sv import ensure_sv_checkpoint; print('SV ckpt', ensure_sv_checkpoint(), flush=True)"
"$MOSS_PY" - "$WHISPER_MODEL" <<'PY'
import sys
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
AutoProcessor.from_pretrained(sys.argv[1]); AutoModelForSpeechSeq2Seq.from_pretrained(sys.argv[1])
print("prefetched", sys.argv[1], flush=True)
PY

for EXP_NAME in $RUNS; do
  # Dual-root, HOME FIRST -- same precedence as submit_pipeline.sh and
  # sbatch_devsim_fanout.sh. Arms predating the fsx move live on home; the
  # cos200k family lives on fsx. Resolving here rather than hardcoding one root
  # is what lets this script score either.
  EXP_ROOT=""
  for _r in "$EXPROOT" "$EXPROOT_FSX"; do
    [[ -d $_r/$EXP_NAME ]] && { EXP_ROOT=$_r/$EXP_NAME; break; }
  done
  [[ -n $EXP_ROOT ]] || { echo "FATAL: no experiment dir for $EXP_NAME" >&2; exit 1; }
  echo "=== $EXP_NAME -> $EXP_ROOT"
  CONFIG=$REPO/config_${EXP_NAME}_16k.json
  FEATURES_DIR=$FEATROOT/$EXP_NAME
  [[ -f $CONFIG ]] || { echo "FATAL: no $CONFIG" >&2; exit 1; }

  for STEP in $STEPS; do
    CKPT=$EXP_ROOT/checkpoints/g_$(printf '%08d' "$STEP")
    [[ -f $CKPT ]] || { echo "FATAL: missing $CKPT" >&2; exit 1; }

    SWEEP=$EXP_ROOT/evaluation_steps/step_$(printf '%08d' "$STEP")
    mkdir -p "$SWEEP/generated" "$SWEEP/metrics" "$SWEEP/references"
    [[ -e $SWEEP/tools ]] || ln -sfn "$VISQOL_SRC" "$SWEEP/tools"

    # Already aggregated on an earlier pass of a requeued job -- skip. The
    # per-subset summary is written last, so its presence means the step is done.
    done_n=0
    for s in $SUBSETS; do [[ -f $SWEEP/metrics/${s}_summary.json ]] && done_n=$((done_n+1)); done
    if [[ $done_n -eq $(echo $SUBSETS | wc -w) ]]; then
      echo "=== SKIP $EXP_NAME @ $STEP (already aggregated)"; continue
    fi

    echo "################################################################"
    echo "### $EXP_NAME @ step $STEP : $(date)"
    echo "################################################################"

    echo "=== synthesis: $(date) ==="
    gpu=0
    for subset in $SUBSETS; do
      CUDA_VISIBLE_DEVICES=$gpu "$ENCODER_PY" inference_spear.py \
        --checkpoint-file "$CKPT" \
        --input-features-dir "$FEATURES_DIR/$subset" \
        --output-dir "$SWEEP/generated/$subset" --device cuda --skip-existing &
      gpu=$((gpu+1))
    done
    wait

    echo "=== UTMOS: $(date) ==="
    gpu=0
    for subset in $SUBSETS; do
      if [[ -f $SWEEP/metrics/${subset}_utmos_summary.json ]]; then
        echo "  skip UTMOS $subset (summary exists)"; gpu=$((gpu+1)); continue
      fi
      CUDA_VISIBLE_DEVICES=$gpu "$MOSS_PY" evaluate_utmos.py \
        --input-manifest "$MANIFEST_ROOT/librispeech_cuts_$subset.jsonl.gz" \
        --audio-root "$AUDIO_ROOT" --generated-dir "$SWEEP/generated" \
        --output-jsonl "$SWEEP/metrics/${subset}_utmos.jsonl" \
        --output-summary "$SWEEP/metrics/${subset}_utmos_summary.json" \
        --device cuda &
      gpu=$((gpu+1))
    done
    wait

    if [[ -f $SIM_SCRIPT ]]; then
      echo "=== SIM: $(date) ==="
      gpu=0
      for subset in $SUBSETS; do
        if [[ -f $SWEEP/metrics/${subset}_sim_summary.json ]]; then
          echo "  skip SIM $subset (summary exists)"; gpu=$((gpu+1)); continue
        fi
        CUDA_VISIBLE_DEVICES=$gpu "$MOSS_PY" "$SIM_SCRIPT" \
          --input-manifest "$MANIFEST_ROOT/librispeech_cuts_$subset.jsonl.gz" \
          --audio-root "$AUDIO_ROOT" --generated-dir "$SWEEP/generated" \
          --generated-suffix _resynthesized --max-seconds 0 \
          --output-jsonl "$SWEEP/metrics/${subset}_sim.jsonl" \
          --output-summary "$SWEEP/metrics/${subset}_sim_summary.json" \
          --device cuda &
        gpu=$((gpu+1))
      done
      wait
    fi

    echo "=== WER: $(date) ==="
    gpu=0
    for subset in $SUBSETS; do
      if [[ -f $SWEEP/metrics/${subset}_wer_summary.json ]]; then
        echo "  skip WER $subset (summary exists)"; gpu=$((gpu+1)); continue
      fi
      CUDA_VISIBLE_DEVICES=$gpu "$MOSS_PY" evaluate_wer.py \
        --input-manifest "$MANIFEST_ROOT/librispeech_cuts_$subset.jsonl.gz" \
        --audio-root "$AUDIO_ROOT" --generated-dir "$SWEEP/generated" \
        --model "$WHISPER_MODEL" \
        --output-jsonl "$SWEEP/metrics/${subset}_wer.jsonl" \
        --output-summary "$SWEEP/metrics/${subset}_wer_summary.json" \
        --device cuda &
      gpu=$((gpu+1))
    done
    wait

    for subset in $SUBSETS; do
      echo "=== PESQ $subset: $(date) ==="
      "$MOSS_PY" evaluate_pesq.py \
        --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
        --audio-root "$AUDIO_ROOT" --generated-dir "$SWEEP/generated" \
        --reference-dir "$SWEEP/references" \
        --output-jsonl "$SWEEP/metrics/${subset}_pesq.jsonl" \
        --output-summary "$SWEEP/metrics/${subset}_pesq_summary.json" \
        --visqol-pairs-csv "$SWEEP/metrics/${subset}_visqol_pairs.csv" \
        --config "$CONFIG" --num-workers 32

      echo "=== STOI $subset: $(date) ==="
      OMP_NUM_THREADS=1 "$MOSS_PY" evaluate_stoi.py \
        --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
        --audio-root "$AUDIO_ROOT" --generated-dir "$SWEEP/generated" \
        --output-jsonl "$SWEEP/metrics/${subset}_stoi.jsonl" \
        --output-summary "$SWEEP/metrics/${subset}_stoi_summary.json" \
        --config "$CONFIG" --also-unaligned --num-workers 32

      echo "=== ViSQOL $subset: $(date) ==="
      # Serial ViSQOL is ~2.5 h per (test-clean + test-other) pass, which over
      # eight (run, step) points would be ~20 h of the sweep's wall-clock on one
      # core. Chunked across the allocation's 32 it is minutes. Exact, not
      # approximate -- see run/visqol_parallel.sh.
      VISQOL_ROOT="$SWEEP/tools/visqol" VISQOL_BIN="$SWEEP/tools/bin/visqol" \
        "$REPO/run/visqol_parallel.sh" \
          "$SWEEP/metrics/${subset}_visqol_pairs.csv" \
          "$SWEEP/metrics/${subset}_visqol.csv" \
          "${VISQOL_NPROC:-28}"
    done

    for subset in $SUBSETS; do
      echo "=== aggregate $subset: $(date) ==="
      sim_args=()
      [[ -f $SWEEP/metrics/${subset}_sim_summary.json ]] \
        && sim_args=(--sim-summary "$SWEEP/metrics/${subset}_sim_summary.json")
      "$MOSS_PY" aggregate_evaluation.py --name "$subset" \
        --pesq-summary "$SWEEP/metrics/${subset}_pesq_summary.json" \
        --utmos-summary "$SWEEP/metrics/${subset}_utmos_summary.json" \
        --visqol-csv "$SWEEP/metrics/${subset}_visqol.csv" \
        --wer-summary "$SWEEP/metrics/${subset}_wer_summary.json" \
        --stoi-summary "$SWEEP/metrics/${subset}_stoi_summary.json" \
        "${sim_args[@]}" \
        --output "$SWEEP/metrics/${subset}_summary.json"
    done

    if [[ $KEEP_AUDIO -eq 0 ]]; then
      echo "=== reclaiming audio for $EXP_NAME @ $STEP ==="
      du -sh "$SWEEP/generated" "$SWEEP/references" 2>/dev/null || true
      rm -rf "$SWEEP/generated" "$SWEEP/references"
    fi
    echo "### DONE $EXP_NAME @ $STEP : $(date)"
  done
done

echo "sweep complete date=$(date)"
