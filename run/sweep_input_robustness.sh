#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=6:00:00
#SBATCH -J hfg_robust_sweep
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/_robustness/logs/%x_%j.log

# Comparative input-robustness sweep: is the 512-d SPEAR vocoder measurably more
# fragile to input perturbation than the 128-d WavCube one?
#
# This is the DIRECT test. It does not rely on the route-b argument, which only
# shows the failure is not specific to HiFi-GAN's architecture - both routes feed
# the same raw un-normalised latent to their first layer, so route-b cannot rule
# out that any consumer of that latent is fragile.
#
# Perturbation is per-channel relative (alpha * sigma_c), which is scale-free by
# construction. That is what makes a 512-d anisotropic latent and a 128-d
# LayerNorm'd one comparable at all: alpha means "this fraction of each channel's
# own spread" in both. It is also the shape a per-channel-normalised DiT actually
# delivers, since its error is isotropic in normalised space and gets multiplied
# by sigma_c on the way out.
#
# Arm B (one global-sigma point, energy-matched) is the pre-registered
# falsification of the conv_pre anisotropy measurement.
#
# DECISION RULE, fixed before running:
#   salmonn2 degrades MUCH faster than wavcube  -> the 512-d vocoder is fragile
#   curves similar                              -> vocoder exonerated directly
#   salmonn2 arm B >= 1.4x arm A at matched energy, and wavcube A ~= B within
#   1.15x                                       -> anisotropy bites
#
# One GPU per vocoder so the two sweeps run concurrently.

set -uo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
ENCODER_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/_robustness
MANIFEST=$ROOT/librispeech_cuts_test-clean-500.jsonl.gz
export TORCH_HOME=/genai/fsx-project/yangxiaoyu/cache/torch
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface

mkdir -p "$ROOT/logs"
cd "$REPO"
[[ -f $MANIFEST ]] || { echo "FATAL: $MANIFEST missing" >&2; exit 1; }

# exp_name : feature_dir : config
EXPERIMENTS=(
  "librispeech_salmonn2_cb256_recon_lam05"
  "librispeech_wavcube"
)
# mode:alpha
ARMS=("none:0.0" "per_channel:0.1" "per_channel:0.2" "per_channel:0.4" "global:0.2")

sweep_one() {
  local gpu=$1 exp=$2
  local features=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan/$exp/test-clean
  local ckpt=/storage/home/yangxiaoyu/experiments/hifi-gan/$exp/checkpoints/g_00200000
  local config=$REPO/config_${exp}_16k.json
  local base=$ROOT/$exp
  mkdir -p "$base/references"

  for arm in "${ARMS[@]}"; do
    local mode=${arm%%:*} alpha=${arm##*:}
    local tag="${mode}_a${alpha}"
    local gen=$base/$tag/generated
    local met=$base/$tag/metrics
    mkdir -p "$gen/test-clean" "$met"
    echo "=== [$exp] $tag : $(date) ===" >&2

    CUDA_VISIBLE_DEVICES=$gpu "$ENCODER_PY" inference_spear.py \
      --checkpoint-file "$ckpt" --input-features-dir "$features" \
      --output-dir "$gen/test-clean" --device cuda --skip-existing \
      --perturb-mode "$mode" --perturb-alpha "$alpha" >/dev/null || {
        echo "FAILED synthesis $exp/$tag" >&2; continue; }

    CUDA_VISIBLE_DEVICES=$gpu "$MOSS_PY" evaluate_utmos.py \
      --input-manifest "$MANIFEST" --audio-root "$AUDIO_ROOT" \
      --generated-dir "$gen" \
      --output-jsonl "$met/utmos.jsonl" --output-summary "$met/utmos.json" \
      --device cuda >/dev/null 2>&1 || echo "FAILED utmos $exp/$tag" >&2

    # STOI and PESQ are CPU and take seconds; the reference tree is a function of
    # the experiment's audio_offset only, so it is shared across arms.
    OMP_NUM_THREADS=1 "$MOSS_PY" evaluate_stoi.py \
      --input-manifest "$MANIFEST" --audio-root "$AUDIO_ROOT" \
      --generated-dir "$gen" --config "$config" \
      --output-jsonl "$met/stoi.jsonl" --output-summary "$met/stoi.json" \
      --num-workers 16 >/dev/null 2>&1 || echo "FAILED stoi $exp/$tag" >&2

    "$MOSS_PY" evaluate_pesq.py \
      --input-manifest "$MANIFEST" --audio-root "$AUDIO_ROOT" \
      --generated-dir "$gen" --reference-dir "$base/references" --config "$config" \
      --output-jsonl "$met/pesq.jsonl" --output-summary "$met/pesq.json" \
      --visqol-pairs-csv "$met/visqol_pairs.csv" \
      --num-workers 16 >/dev/null 2>&1 || echo "FAILED pesq $exp/$tag" >&2

    # WER last: it is ~4 min and dominates, so everything cheap is already banked.
    CUDA_VISIBLE_DEVICES=$gpu "$MOSS_PY" evaluate_wer.py \
      --input-manifest "$MANIFEST" --audio-root "$AUDIO_ROOT" \
      --generated-dir "$gen" --model openai/whisper-large-v3 \
      --output-jsonl "$met/wer.jsonl" --output-summary "$met/wer.json" \
      --device cuda >/dev/null 2>&1 || echo "FAILED wer $exp/$tag" >&2

    echo "=== [$exp] $tag done : $(date) ===" >&2
  done
}

echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
# Prefetch once so the two concurrent sweeps do not race on the shared caches.
"$MOSS_PY" -c "import torch; torch.hub.load('tarepan/SpeechMOS:v1.2.0','utmos22_strong',trust_repo=True); print('utmos ok',flush=True)"
"$MOSS_PY" -c "
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
AutoProcessor.from_pretrained('openai/whisper-large-v3')
AutoModelForSpeechSeq2Seq.from_pretrained('openai/whisper-large-v3')
print('whisper ok', flush=True)"

sweep_one 0 "${EXPERIMENTS[0]}" &
pid0=$!
sweep_one 1 "${EXPERIMENTS[1]}" &
pid1=$!
wait $pid0; wait $pid1
echo "complete date=$(date)"
