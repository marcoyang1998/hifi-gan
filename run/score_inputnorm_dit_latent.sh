#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH -p a100
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=2:00:00
#SBATCH -J tts_inputnorm
#SBATCH -o /storage/home/yangxiaoyu/experiments/tts_robustvoc/logs/%x_%j.log
#
# Does the CHANNEL-NORMALISED vocoder decode the DiT's predicted latents better?
#
# The weight probe says no: normalisation is provably an exact reparameterisation
# of conv_pre, and the learned sensitivity profile did not flatten - bulk spread
# p95/p5 5.60x -> 5.64x, CV 0.853 -> 0.946, and Spearman(raw-space weight, sigma)
# went the WRONG way, -0.711 -> -0.879. But that is a prediction from the weights,
# not a measurement of the thing we care about, so measure it.
#
# BOTH CELLS, same reason as the noiseaug test: a vocoder can look better on DiT
# output merely by being blunter. The GT-latent cell separates "genuinely more
# tolerant" from "uniformly different".
#
# The GT cell does NOT re-vocode. The pipeline's own in-job eval already ran this
# exact checkpoint over the same GT features (2620 wavs); scoring those on the
# 1127-clip manifest is identical by construction and ~10 min instead of hours.
#
# NORMALISATION IS HANDLED, AND MUST NOT BE DOUBLE-APPLIED. This checkpoint has
# normalize_input=true with input_stats embedded in its own config.json, so
# inference_spear.py applies (x-mu)/sigma itself. The predicted latents were
# confirmed to live in the same raw un-normalised space as the GT features
# (median std_pred/std_gt 0.98, 99.8% of channels within 10%), so the embedded
# GT-derived stats are the correct ones for them too.

set -uo pipefail
cd /storage/home/yangxiaoyu/workspace/hifi-gan
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface
export TORCH_HOME=/genai/fsx-project/yangxiaoyu/cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

REPO=/storage/home/yangxiaoyu/workspace/unified_encoder
ENC_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
TTS=/genai/fsx-project/yangxiaoyu/experiments/tts_eval/ours
MANIFEST=$TTS/lspc_test_clean_cuts.jsonl.gz
REFMAP=$TTS/sim_reference_map.jsonl
EXP=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_salmonn2_cb256_recon_lam05_inputnorm
CKPT=$EXP/checkpoints/g_00200000
HOME_OUT=/storage/home/yangxiaoyu/experiments/tts_robustvoc
DIT_GEN=/genai/fsx-project/yangxiaoyu/experiments/tts_robustvoc/dit_latent_inputnorm/generated
GT_GEN=$EXP/evaluation/generated

mkdir -p "$HOME_OUT/logs"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
[ -f "$CKPT" ] || { echo "FATAL: no checkpoint $CKPT" >&2; exit 1; }
[ -f "$MANIFEST" ] && [ -f "$REFMAP" ] || { echo "FATAL: manifest/refmap missing" >&2; exit 1; }
grep -oE '"normalize_input": (true|false)|"input_channels": [0-9]+' "$(dirname "$CKPT")/config.json"

# --- synthesise the DiT-latent cell -----------------------------------------
# --input-features-dir is given at the level ABOVE test-clean so the mirrored
# output tree lands at <gen>/test-clean/<spk>/<chap>/<utt>_resynthesized.wav,
# which is what evaluation_utils.generated_path reconstructs. Feed the
# predictions DIRECTLY: only 3.9% carry GT duration, so any resize would delete
# real speech (up to 418 frames) and inflate WER with pure deletions.
mkdir -p "$DIT_GEN"
echo "=== synthesis (DiT latents): $(date) ==="
CUDA_VISIBLE_DEVICES=0 "$ENC_PY" inference_spear.py \
  --checkpoint-file "$CKPT" --input-features-dir "$TTS/features" \
  --output-dir "$DIT_GEN" --device cuda --skip-existing >/dev/null || {
    echo "FATAL: synthesis failed" >&2; exit 1; }
echo "synthesised $(find "$DIT_GEN" -name '*_resynthesized.wav' | wc -l) wavs (expect 1127)"

# score <tag> <generated-dir> <gpu>
score () {
  # Two separate `local` statements on purpose: bash declares every name in a
  # single `local` before running the assignments, so `local tag=$1 M=.../$tag/...`
  # expands $tag while it is still an unset local and dies under `set -u`.
  local tag=$1 gen=$2 gpu=$3
  local M=$HOME_OUT/$tag/metrics
  mkdir -p "$M"
  for f in "$M"/wer.jsonl "$M"/utmos.jsonl "$M"/sim.jsonl; do
    [ -e "$f" ] && { echo "FATAL: stale $f; move it aside" >&2; return 1; }
  done
  echo "=== score $tag on GPU$gpu: $(date) ==="
  CUDA_VISIBLE_DEVICES=$gpu "$MOSS_PY" evaluate_wer.py \
    --input-manifest "$MANIFEST" --audio-root "$AUDIO_ROOT" --generated-dir "$gen" \
    --model openai/whisper-large-v3 \
    --output-jsonl "$M/wer.jsonl" --output-summary "$M/wer_summary.json" --device cuda
  CUDA_VISIBLE_DEVICES=$gpu "$MOSS_PY" evaluate_utmos.py \
    --input-manifest "$MANIFEST" --audio-root "$AUDIO_ROOT" --generated-dir "$gen" \
    --output-jsonl "$M/utmos.jsonl" --output-summary "$M/utmos_summary.json" --device cuda
  # --reference-map, not bare SIM: every existing row in this table is
  # metric="sim-o-cross-sentence"; omitting it yields plain sim-o and compares
  # against nothing.
  CUDA_VISIBLE_DEVICES=$gpu "$MOSS_PY" "$REPO/spear_gen_tts/evaluate_sim.py" \
    --input-manifest "$MANIFEST" --audio-root "$AUDIO_ROOT" --generated-dir "$gen" \
    --reference-map "$REFMAP" \
    --output-jsonl "$M/sim.jsonl" --output-summary "$M/sim_summary.json" --device cuda
  echo "=== done $tag: $(date) ==="
}

score dit_latent_inputnorm "$DIT_GEN" 0 &
p0=$!
score gt_latent_inputnorm  "$GT_GEN"  1 &
p1=$!
wait $p0; wait $p1

echo
echo "### TABLE  LibriSpeech-PC test-clean cross-sentence, 1127 clips"
"$ENC_PY" - <<'PY'
import json, pathlib
R = "/storage/home/yangxiaoyu/experiments"
rows = [
    ("real audio (topline)",       f"{R}/tts_eval/topline"),
    ("GT  + STANDARD voc",         f"{R}/tts_eval_gtlatent/ours"),
    ("GT  + NOISEAUG voc",         f"{R}/tts_robustvoc/gt_latent"),
    ("GT  + INPUTNORM voc",        f"{R}/tts_robustvoc/gt_latent_inputnorm"),
    ("DiT + STANDARD voc",         f"{R}/tts_eval/ours"),
    ("DiT + NOISEAUG voc",         f"{R}/tts_robustvoc/dit_latent"),
    ("DiT + INPUTNORM voc",        f"{R}/tts_robustvoc/dit_latent_inputnorm"),
]
print(f"{'':<24}{'WER %':>8}{'SIM-o':>8}{'UTMOS':>8}{'n':>7}")
for name, root in rows:
    g = {}
    for m in ("wer", "sim", "utmos"):
        f = pathlib.Path(root) / "metrics" / f"{m}_summary.json"
        if f.exists():
            d = json.load(open(f))
            g[m] = (d["corpus_wer"]*100, d.get("utterances")) if "corpus_wer" in d \
                   else (d["scores"]["mean"], d["scores"]["count"])
    n = (g.get("wer") or g.get("sim") or (0, 0))[1]
    fmt = lambda k, p: (f"{g[k][0]:>8.{p}f}" if k in g else f"{'-':>8}")
    print(f"{name:<24}{fmt('wer',2)}{fmt('sim',3)}{fmt('utmos',3)}{n or '-':>7}")
PY
echo "complete $(date)"
