#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_dev
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=8:00:00
#SBATCH -J hfg_sweep_metrics
#SBATCH -o /home/yangxiaoyu/workspace/unified_encoder/logs/%x_%j.log
#
# Score an already-trained route-A vocoder at generator checkpoints other than the
# final one, on the full metric set. Synthesises first when the wavs are absent,
# so this works both for arms whose ckpt_sweep audio is still on disk and for the
# paper-table arms whose evaluation/ trees were pruned on 2026-08-30.
#
# WHY. The final checkpoint is not the best one. On the 361M/200k arm PESQ spans
# 2.7534 (g_00200000, the published number) to 2.9439 (g_00185000) -- a 0.19
# spread, wider than the arm-vs-arm gaps the paper interprets. Every published
# resynthesis row was read off g_00200000 alone and inherits that selection noise.
#
# STAGE ORDER IS BY PRIORITY: UTMOS -> SIM -> WER first, then PESQ, then STOI and
# ViSQOL. If an allocation dies mid-run the metrics that matter most are already
# on disk, and every stage is individually skip-guarded so a resubmit resumes.
#
# PESQ rebuilds evaluation/references/ on demand (evaluate_pesq.py:68-75), so the
# pruned reference dirs are not a blocker -- but it must run BEFORE ViSQOL, which
# consumes the _visqol_pairs.csv and the 16-bit degraded copies PESQ writes.
#
# WRITES TO ckpt_sweep/ ONLY, never evaluation/, so published numbers are safe.
#
#   ARM=librispeech_salmonn2_06b_resid_b05 STEPS="180000 185000 190000 195000" \
#     sbatch run/sbatch_ckpt_sweep_metrics.sh
set -uo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
ENCODER_PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
STOI_PY=$MOSS_PY
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
FEATURES_ROOT=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan
# Per-checkpoint reference scratch. MUST NOT be the shared $EVAL_ROOT/references:
# evaluate_pesq.py writes the 16-bit *_degraded16.wav copy of the GENERATED audio
# next to the reference wav, guarded by `if not degraded_file.is_file()`. Point
# every checkpoint at one shared dir and the first one to run wins -- every later
# checkpoint's ViSQOL then silently re-scores the first checkpoint's audio and
# comes back byte-identical. PESQ is unaffected (it reads the float array direct).
# On fsx, not home: ~3.5 GB per checkpoint against a 1 TB home quota.
REF_SCRATCH=${REF_SCRATCH:-/genai/fsx-project/yangxiaoyu/scratch/ckpt_sweep_refs}
SPEAR_GEN_TTS=/storage/home/yangxiaoyu/workspace/unified_encoder/spear_gen_tts
SIM_SCRIPT=$SPEAR_GEN_TTS/evaluate_sim.py
VISQOL_SRC=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/evaluation/tools
WHISPER_MODEL=openai/whisper-large-v3
export TORCH_HOME=/genai/fsx-project/yangxiaoyu/cache/torch
export HF_HOME=/genai/fsx-project/yangxiaoyu/cache/huggingface
export VISQOL_ROOT=$VISQOL_SRC/visqol
export VISQOL_BIN=$VISQOL_SRC/bin/visqol

ARM=${ARM:?set ARM to the hifi-gan experiment name}
STEPS=${STEPS:?set STEPS, space-separated generator steps}
NPROC=${NPROC:-28}
KEEP_AUDIO=${KEEP_AUDIO:-1}
# RUN_VISQOL=0 drops the ViSQOL stage (~10 min of a ~56 min per-checkpoint cell).
# The stage is BACKFILLABLE: PESQ still writes ${subset}_visqol_pairs.csv, and with
# KEEP_AUDIO=1 the generated wavs stay on disk, so a later resubmit with
# RUN_VISQOL=1 scores ViSQOL without re-synthesising. The cost of skipping is that
# the aggregate has no `visqol_speech` key and tools/collect_capacity_table.py
# rejects the cell ("BAD counts") until the backfill lands.
RUN_VISQOL=${RUN_VISQOL:-1}
# Which speaker embedder; see pipeline_common.sh. `ecapa` is the default and
# keeps the untagged filenames, so the aggregate's SIM column stays on the
# published scale. wavlm-base-plus-sv's 512-d cosines are not.
SIM_EMBEDDER=${SIM_EMBEDDER:-ecapa}
# SIM_KEY must match aggregate_evaluation.py's SIM_KEYS: the aggregate reserves
# the bare `sim` key for ecapa, so the verification below has to look for
# whichever key this embedder actually writes.
case "$SIM_EMBEDDER" in
  ecapa)              SIM_TAG="" ; SIM_KEY=sim ;;
  wavlm-base-plus-sv) SIM_TAG="_wavlmsv"; SIM_KEY=sim_wavlm_base_plus_sv ;;
  *) echo "FATAL: SIM_EMBEDDER=$SIM_EMBEDDER is not one of ecapa, wavlm-base-plus-sv" >&2
     exit 1 ;;
esac

declare -A EXPECT=( [test-clean]=2620 [test-other]=2939 )

for r in /storage/home/yangxiaoyu/experiments/hifi-gan \
         /genai/fsx-project/yangxiaoyu/experiments/hifi-gan; do
  if [ -d "$r/$ARM" ]; then EXP_ROOT=$r/$ARM; break; fi
done
[ -n "${EXP_ROOT:-}" ] || { echo "FATAL: no experiment dir for $ARM" >&2; exit 1; }

EVAL_ROOT=$EXP_ROOT/evaluation
FEATURES_DIR=$FEATURES_ROOT/$ARM
CONFIG=$REPO/config_${ARM}_16k.json
[ -f "$CONFIG" ] || { echo "FATAL: missing $CONFIG" >&2; exit 1; }
[ -d "$FEATURES_DIR/test-clean" ] || { echo "FATAL: no features at $FEATURES_DIR" >&2; exit 1; }
[ "$RUN_VISQOL" = 0 ] || [ -x "$VISQOL_BIN" ] || { echo "FATAL: no visqol binary" >&2; exit 1; }

cd "$REPO"
echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
echo "arm=$ARM  steps='$STEPS'  exp_root=$EXP_ROOT  sim_embedder=$SIM_EMBEDDER  run_visqol=$RUN_VISQOL"

# transformers reports torchcodec "available" from a find_spec check alone; the
# actual import fails in this env and evaluate_wer.py then records every
# utterance as an error while still exiting 0. evaluate_wer.py carries the fix --
# assert it is present rather than discovering a null WER column hours later.
grep -q '_torchcodec_available = False' "$REPO/evaluate_wer.py" \
  || { echo "FATAL: evaluate_wer.py is missing the torchcodec guard" >&2; exit 1; }

"$MOSS_PY" - <<'PY' || { echo "FATAL: moss-audio env broken" >&2; exit 1; }
import torch, torchaudio, transformers, pystoi
assert torch.cuda.is_available(), "no CUDA visible"
print(f"env ok: torch {torch.__version__}, {torch.cuda.device_count()} gpu(s)", flush=True)
PY

# Prefetch once; two workers racing on one local_dir corrupts the download.
"$MOSS_PY" -c "import torch; torch.hub.load('tarepan/SpeechMOS:v1.2.0','utmos22_strong',trust_repo=True); print('utmos ok',flush=True)" || exit 1
"$MOSS_PY" - "$SPEAR_GEN_TTS" "$SIM_EMBEDDER" <<'PY' || exit 1
import sys
sys.path.insert(0, sys.argv[1])
from wavlm_sv import ensure_embedder
print("sv", sys.argv[2], ensure_embedder(sys.argv[2]), flush=True)
PY
"$MOSS_PY" - "$WHISPER_MODEL" <<'PY' || exit 1
import sys
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
AutoProcessor.from_pretrained(sys.argv[1]); AutoModelForSpeechSeq2Seq.from_pretrained(sys.argv[1])
print("whisper ok", flush=True)
PY

count_wavs() { find "$1" -name '*_resynthesized.wav' 2>/dev/null | wc -l; }

# Skip-guards test VALIDITY, not existence. A scorer that fails on every
# utterance still writes a summary and still exits 0 -- the torchcodec WER bug
# produced exactly that, 479 bytes of "corpus_wer: null over 0 utterances". A
# guard keyed on the file existing would skip past those forever; keyed on the
# count matching, a resubmit silently repairs them.
have_valid() {  # have_valid <summary_json> <expected_count>
  [ -f "$1" ] || return 1
  "$MOSS_PY" - "$1" "$2" <<'PY'
import json, sys
try:
    d = json.load(open(sys.argv[1]))
except Exception:
    sys.exit(1)
n = d.get("scores", {}).get("count", d.get("utterances"))
sys.exit(0 if n == int(sys.argv[2]) else 1)
PY
}

rc=0
for step in $STEPS; do
  g=$(printf 'g_%08d' "$step")
  CKPT=$EXP_ROOT/checkpoints/$g
  OUT=$EXP_ROOT/ckpt_sweep/$g
  M=$OUT/metrics
  case "$OUT" in "$EVAL_ROOT"|"$EVAL_ROOT"/*)
    echo "FATAL: refusing to write into $EVAL_ROOT" >&2; exit 1 ;;
  esac
  [ -f "$CKPT" ] || { echo "== $g: checkpoint absent, skipping"; rc=1; continue; }
  mkdir -p "$M"

  need_synth=0
  for subset in test-clean test-other; do
    [ "$(count_wavs "$OUT/generated/$subset")" = "${EXPECT[$subset]}" ] || need_synth=1
  done
  if [ "$need_synth" = 1 ]; then
    echo "=== $g synthesis $(date)"
    mkdir -p "$OUT/generated"
    CUDA_VISIBLE_DEVICES=0 "$ENCODER_PY" inference_spear.py --checkpoint-file "$CKPT" \
      --input-features-dir "$FEATURES_DIR/test-clean" \
      --output-dir "$OUT/generated/test-clean" --device cuda --skip-existing & p1=$!
    CUDA_VISIBLE_DEVICES=1 "$ENCODER_PY" inference_spear.py --checkpoint-file "$CKPT" \
      --input-features-dir "$FEATURES_DIR/test-other" \
      --output-dir "$OUT/generated/test-other" --device cuda --skip-existing & p2=$!
    sok=1; for p in $p1 $p2; do wait "$p" || { sok=0; rc=1; }; done
    [ "$sok" = 1 ] || { echo "== $g: synthesis failed"; continue; }
  fi
  short=0
  for subset in test-clean test-other; do
    n=$(count_wavs "$OUT/generated/$subset")
    [ "$n" = "${EXPECT[$subset]}" ] || { echo "== $g: $subset has $n wavs, want ${EXPECT[$subset]}"; short=1; }
  done
  [ "$short" = 0 ] || { echo "== $g: incomplete audio, skipping"; rc=1; continue; }

  for stage in utmos sim wer; do
    echo "=== $g ${stage^^} $(date)"
    # Only SIM is embedder-dependent, and only the non-default embedder is
    # tagged, so `tag` is empty for every other stage and for ecapa.
    case $stage in sim) tag=$SIM_TAG ;; *) tag="" ;; esac
    for dev_subset in "0 test-clean" "1 test-other"; do
      set -- $dev_subset
      [ -f "$M/$2_${stage}${tag}_summary.json" ] && have_valid "$M/$2_${stage}${tag}_summary.json" "${EXPECT[$2]}" \
        && { echo "  skip $stage $2"; continue; }
      # Every evaluate_*.py resumes from its per-utterance jsonl and treats a
      # present cut_id as done -- including one whose record is an error. So a
      # jsonl left by a failed run makes the retry a silent no-op that rewrites
      # the same empty summary. Move stale outputs aside (keep, don't delete, so
      # the failure stays inspectable) before re-running.
      for stale in "$M/$2_${stage}${tag}_summary.json" "$M/$2_${stage}${tag}.jsonl"; do
        [ -e "$stale" ] && { mv -f "$stale" "$stale.broken"; echo "  reset stale $(basename "$stale")"; }
      done
      case $stage in
        utmos) CUDA_VISIBLE_DEVICES=$1 "$MOSS_PY" evaluate_utmos.py \
                 --input-manifest "$MANIFEST_ROOT/librispeech_cuts_$2.jsonl.gz" \
                 --audio-root "$AUDIO_ROOT" --generated-dir "$OUT/generated" \
                 --output-jsonl "$M/$2_utmos.jsonl" \
                 --output-summary "$M/$2_utmos_summary.json" --device cuda & ;;
        sim)   CUDA_VISIBLE_DEVICES=$1 "$MOSS_PY" "$SIM_SCRIPT" \
                 --input-manifest "$MANIFEST_ROOT/librispeech_cuts_$2.jsonl.gz" \
                 --audio-root "$AUDIO_ROOT" --generated-dir "$OUT/generated" \
                 --generated-suffix _resynthesized --max-seconds 0 \
                 --embedder "$SIM_EMBEDDER" \
                 --output-jsonl "$M/$2_sim${SIM_TAG}.jsonl" \
                 --output-summary "$M/$2_sim${SIM_TAG}_summary.json" --device cuda & ;;
        wer)   CUDA_VISIBLE_DEVICES=$1 "$MOSS_PY" evaluate_wer.py \
                 --input-manifest "$MANIFEST_ROOT/librispeech_cuts_$2.jsonl.gz" \
                 --audio-root "$AUDIO_ROOT" --generated-dir "$OUT/generated" \
                 --model "$WHISPER_MODEL" \
                 --output-jsonl "$M/$2_wer.jsonl" \
                 --output-summary "$M/$2_wer_summary.json" --device cuda & ;;
      esac
    done
    wait
  done

  for subset in test-clean test-other; do
    REF=$REF_SCRATCH/$ARM/$g
    if ! have_valid "$M/${subset}_pesq_summary.json" "${EXPECT[$subset]}"; then
      echo "=== $g PESQ $subset $(date)"
      mkdir -p "$REF"
      "$MOSS_PY" evaluate_pesq.py \
        --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
        --audio-root "$AUDIO_ROOT" --generated-dir "$OUT/generated" \
        --reference-dir "$REF" \
        --output-jsonl "$M/${subset}_pesq.jsonl" \
        --output-summary "$M/${subset}_pesq_summary.json" \
        --visqol-pairs-csv "$M/${subset}_visqol_pairs.csv" \
        --config "$CONFIG" --num-workers 32 || rc=1
    fi
    if ! have_valid "$M/${subset}_stoi_summary.json" "${EXPECT[$subset]}"; then
      echo "=== $g STOI $subset $(date)"
      OMP_NUM_THREADS=1 "$STOI_PY" evaluate_stoi.py \
        --input-manifest "$MANIFEST_ROOT/librispeech_cuts_${subset}.jsonl.gz" \
        --audio-root "$AUDIO_ROOT" --generated-dir "$OUT/generated" \
        --output-jsonl "$M/${subset}_stoi.jsonl" \
        --output-summary "$M/${subset}_stoi_summary.json" \
        --config "$CONFIG" --also-unaligned --num-workers 32 || rc=1
    fi
    if [ "$RUN_VISQOL" != 0 ] && [ ! -s "$M/${subset}_visqol.csv" ]; then
      echo "=== $g ViSQOL $subset $(date)"
      bash "$REPO/run/visqol_parallel.sh" \
        "$M/${subset}_visqol_pairs.csv" "$M/${subset}_visqol.csv" "$NPROC" || rc=1
    fi
    VISQOL_ARG=(--visqol-csv "$M/${subset}_visqol.csv")
    [ "$RUN_VISQOL" = 0 ] && VISQOL_ARG=()
    "$MOSS_PY" aggregate_evaluation.py --name "$subset" \
      --pesq-summary "$M/${subset}_pesq_summary.json" \
      --utmos-summary "$M/${subset}_utmos_summary.json" \
      "${VISQOL_ARG[@]}" \
      --wer-summary "$M/${subset}_wer_summary.json" \
      --stoi-summary "$M/${subset}_stoi_summary.json" \
      --sim-summary "$M/${subset}_sim${SIM_TAG}_summary.json" \
      --output "$M/${subset}_summary.json" || rc=1
  done
  # The per-checkpoint reference scratch is ~3.5 GB and is only needed while
  # ViSQOL runs; regenerating it costs one PESQ pass. Reclaim immediately.
  rm -rf "$REF_SCRATCH/$ARM/$g"
  [ "$KEEP_AUDIO" = "0" ] && rm -rf "$OUT/generated"
done

# Every scorer exits 0 on per-utterance failure and writes a short summary, so a
# clean exit code proves nothing. Verify counts -- this is what caught the WER bug.
echo "### verification $(date)"
for step in $STEPS; do
  g=$(printf 'g_%08d' "$step"); M=$EXP_ROOT/ckpt_sweep/$g/metrics
  for subset in test-clean test-other; do
    f=$M/${subset}_summary.json
    [ -f "$f" ] || { echo "MISSING $g/$subset aggregate"; rc=1; continue; }
    "$MOSS_PY" - "$f" "${EXPECT[$subset]}" "$g/$subset" "$SIM_KEY" "$RUN_VISQOL" <<'PY' || rc=1
import json, sys
d = json.load(open(sys.argv[1])); want = int(sys.argv[2]); tag = sys.argv[3]
keys = ["pesq_wb", "stoi", "utmos22_strong", sys.argv[4]]
# Only demand ViSQOL when the stage actually ran; see RUN_VISQOL in the header.
if sys.argv[5] != "0":
    keys.insert(3, "visqol_speech")
bad = []
for k in keys:
    if d.get(k, {}).get("count") != want: bad.append(f"{k}={d.get(k,{}).get('count')}")
if d.get("whisper_wer", {}).get("utterances") != want:
    bad.append(f"wer={d.get('whisper_wer',{}).get('utterances')}")
print(f"{'FAIL' if bad else 'ok  '} {tag} want {want}" + (f" -- {', '.join(bad)}" if bad else ""))
sys.exit(1 if bad else 0)
PY
  done
done
echo "### exit=$rc $(date)"
exit $rc
