#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH -p a100
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=1:00:00
#SBATCH -J tts_robustvoc_gt
#SBATCH -o /storage/home/yangxiaoyu/experiments/tts_robustvoc/logs/%x_%j.log
#
# Fills in the ONE missing cell of the robust-vocoder table: GT latent decoded by
# the noise-augmented vocoder (g_00240000), scored on the 1127-clip LibriSpeech-PC
# cross-sentence set.
#
# WHY THIS CELL MATTERS. The DiT-latent cell alone cannot be read. A vocoder can
# look better on DiT output just by being blunter - less sharp everywhere, so less
# punished by a bad input. The GT-latent cell is the control that separates
# "genuinely more tolerant of off-manifold input" from "uniformly worse":
#   GT unchanged, DiT improves -> real robustness win
#   both drop                  -> just a worse vocoder; ignore the DiT gain
#   both improve               -> better vocoder, nothing to do with robustness
#   GT drops, DiT improves     -> fidelity/robustness trade; judge on net
#
# WHY IT DOES NOT VOCODE. sbatch_robust_vocoder_test.sh's gt_latent cell passes
# --input-features-dir <embeddings-root>, the level ABOVE the splits, so
# inference_spear.feature_files() rglobs all 292,367 safetensors (every split
# including train-clean-360) instead of test-clean's 2,620. At the measured
# 744 wav/min that is ~6.5 h of vocoding and ~135 GB of wav against a 4 h
# walltime: the job is killed mid-train-clean-360 and the cell's metrics never
# run, while the summary table still prints with a "-" that reads like an
# oversight rather than a failure.
#
# It is also unnecessary work. The pipeline's own in-job eval already vocoded
# test-clean with the SAME checkpoint and the SAME features - the fsx feature dir
# for the noiseaug run is a symlink to the baseline's - in a single clean pass
# (2620 wavs, 04:18-04:21). Scoring those is identical by construction and takes
# ~10 min instead of 6.5 h.
#
# Everything here mirrors sbatch_robust_vocoder_test.sh's cell() exactly so the
# row is comparable with the four that already exist: same manifest, same
# --reference-map (SIM must read metric="sim-o-cross-sentence"; dropping the flag
# would silently produce plain sim-o and compare against nothing).

set -uo pipefail
cd /storage/home/yangxiaoyu/workspace/hifi-gan
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface
export TORCH_HOME=/genai/fsx-project/yangxiaoyu/cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

REPO=/storage/home/yangxiaoyu/workspace/unified_encoder
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
TTS=/genai/fsx-project/yangxiaoyu/experiments/tts_eval/ours
MANIFEST=$TTS/lspc_test_clean_cuts.jsonl.gz
REFMAP=$TTS/sim_reference_map.jsonl

# --generated-dir is the level ABOVE test-clean: evaluation_utils.generated_path
# rebuilds <gen>/test-clean/<spk>/<chap>/<utt>_resynthesized.wav from the audio
# path relative to --audio-root. Passing the test-clean dir itself would make
# every lookup miss and bank 1127 error rows at exit code 0.
GEN=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_salmonn2_cb256_recon_lam05_noiseaug_ft/evaluation/generated
M=/storage/home/yangxiaoyu/experiments/tts_robustvoc/gt_latent/metrics

mkdir -p "$M" "$(dirname "$(dirname "$M")")/logs"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"

# --- preflight ---------------------------------------------------------------
[ -f "$MANIFEST" ] || { echo "FATAL: manifest missing: $MANIFEST" >&2; exit 1; }
[ -f "$REFMAP" ]   || { echo "FATAL: refmap missing: $REFMAP" >&2; exit 1; }
[ -d "$GEN/test-clean" ] || { echo "FATAL: $GEN/test-clean missing" >&2; exit 1; }
n_wav=$(find "$GEN/test-clean" -name '*_resynthesized.wav' | wc -l)
echo "generated wavs under $GEN/test-clean : $n_wav (expect 2620)"
[ "$n_wav" -ge 1127 ] || { echo "FATAL: too few wavs" >&2; exit 1; }

# The evaluators append to --output-jsonl and skip cut_ids already present, then
# summarise the WHOLE file. A stale jsonl would republish old scores in seconds
# with no warning, so refuse rather than silently resume.
for f in "$M"/wer.jsonl "$M"/utmos.jsonl "$M"/sim.jsonl; do
  [ -e "$f" ] && { echo "FATAL: $f already exists; move it aside first" >&2; exit 1; }
done
echo "=== scoring: $(date) ==="

# WER is the long pole (~5 min); UTMOS+SIM share the other GPU.
CUDA_VISIBLE_DEVICES=0 "$MOSS_PY" evaluate_wer.py \
  --input-manifest "$MANIFEST" --audio-root "$AUDIO_ROOT" \
  --generated-dir "$GEN" --model openai/whisper-large-v3 \
  --output-jsonl "$M/wer.jsonl" --output-summary "$M/wer_summary.json" \
  --device cuda &
wer_pid=$!

(
  CUDA_VISIBLE_DEVICES=1 "$MOSS_PY" evaluate_utmos.py \
    --input-manifest "$MANIFEST" --audio-root "$AUDIO_ROOT" \
    --generated-dir "$GEN" \
    --output-jsonl "$M/utmos.jsonl" --output-summary "$M/utmos_summary.json" \
    --device cuda
  CUDA_VISIBLE_DEVICES=1 "$MOSS_PY" "$REPO/spear_gen_tts/evaluate_sim.py" \
    --input-manifest "$MANIFEST" --audio-root "$AUDIO_ROOT" \
    --generated-dir "$GEN" --reference-map "$REFMAP" \
    --output-jsonl "$M/sim.jsonl" --output-summary "$M/sim_summary.json" \
    --device cuda
) &
rest_pid=$!

wait $wer_pid; wer_rc=$?
wait $rest_pid; rest_rc=$?
echo "=== scored: $(date)  wer_rc=$wer_rc rest_rc=$rest_rc ==="

echo
echo "### TABLE  LibriSpeech-PC test-clean cross-sentence, 1127 clips"
/home/yangxiaoyu/miniconda3/envs/encoder/bin/python - <<'PY'
import json, pathlib
rows = [
    ("real audio (topline)",        "/storage/home/yangxiaoyu/experiments/tts_eval/topline"),
    ("GT latent  + STANDARD voc",   "/storage/home/yangxiaoyu/experiments/tts_eval_gtlatent/ours"),
    ("GT latent  + ROBUST voc",     "/storage/home/yangxiaoyu/experiments/tts_robustvoc/gt_latent"),
    ("DiT latent + STANDARD voc",   "/storage/home/yangxiaoyu/experiments/tts_eval/ours"),
    ("DiT latent + ROBUST voc",     "/storage/home/yangxiaoyu/experiments/tts_robustvoc/dit_latent"),
]
print(f"{'':<28}{'WER %':>8}{'SIM-o':>8}{'UTMOS':>8}{'n':>7}")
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
    print(f"{name:<28}{fmt('wer',2)}{fmt('sim',3)}{fmt('utmos',3)}{n or '-':>7}")
PY
echo "complete $(date)"
