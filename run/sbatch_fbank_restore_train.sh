#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:2
#SBATCH --cpus-per-task=64
#SBATCH --mem=320G
#SBATCH --time=12:00:00
#SBATCH -J hfg_fbank_restore
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/logs/%x_%j.log
#
# Rebuild the TRAIN splits of BOTH fbank feature trees, and nothing else.
#
#   sbatch run/sbatch_fbank_restore_train.sh
#   sbatch --export=ALL,ARMS="librispeech_fbank100:1" run/sbatch_fbank_restore_train.sh
#
# WHY THIS EXISTS rather than the RESTORE.md incantation
# (`./run/submit_pipeline.sh librispeech_fbank100 <none> extract`): that CHAINS
# extract -> verify -> train_eval, and for an arm that already has g_00200000 the
# chain lands in the EVAL half and re-scores a published arm's evaluation/ as a
# side effect of a disk restore. This is the disk restore alone. Same reasoning
# as run/sbatch_restore_train_features.sh, which does the equivalent for the
# SPEAR trees; fbank needs its own because extract_fbank_features.py has a
# different CLI (--stack, no encoder checkpoint) and no FRONTEND case.
#
# TRAIN ONLY, DELIBERATELY. dev-clean/dev-other/test-clean/test-other survived
# the 2026-08-24 prune and the published numbers for librispeech_fbank100 and
# librispeech_fbank50 rest on exactly those bytes. Re-extracting them to make the
# tree uniform would put the measurement inputs at risk to tidy up the less
# sensitive side. Only train-all-shuf is passed below.
#
# WHY A GPU NODE FOR CPU WORK. lhotse Fbank is pure CPU and both extractions run
# with --device cpu; the two A100s go unused. cpu_lowest was tried first and is
# the wrong queue here: its GrpTRES (cpu=192, mem=384G) is shared across ALL
# users of the QOS, so with the partition busy two 46-core/80G jobs sat
# PD (QOSGrpMemLimit) indefinitely. One allocation on a 64-core GPU node runs
# both trees concurrently at high priority instead, and costs one job slot.
# a100_dev would also work for one tree but its 2-node per-user cap cannot hold
# two of these plus anything else.
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

# "<arm>:<stack>" pairs. The stack factor is what makes a 50 Hz tree a 50 Hz
# tree: extracting librispeech_fbank50 with stack 1 would write 128-d 100 Hz
# features that have the right dtype and a plausible shape, so training would
# start against a config declaring input_channels 256 and either fail late or
# silently mismatch. The pairing is asserted below, not trusted.
ARMS=${ARMS:-"librispeech_fbank100:1 librispeech_fbank50:2"}

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python   # has lhotse
FEATURES_ROOT=/genai/fsx-project/yangxiaoyu/embeddings/hifi-gan
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
NPROC=8

echo "host=$(hostname) date=$(date) job=${SLURM_JOB_ID:-none}"
echo "arms='$ARMS' cpus=${SLURM_CPUS_PER_TASK:-?}"
cd "$REPO"

restore_one() {
  local arm=$1 stack=$2 port=$3
  local F=$FEATURES_ROOT/$arm
  local tag="[$arm]"

  case "$arm:$stack" in
    librispeech_fbank100:1|librispeech_fbank50:2) ;;
    *) echo "$tag FATAL: refusing stack=$stack (want fbank100:1 or fbank50:2)" >&2; return 1 ;;
  esac
  [[ -d $F ]] || { echo "$tag FATAL: no feature tree at $F" >&2; return 1; }

  # Counts are of FILES, not of the speaker directories `ls <split>` would show:
  # the layout is <split>/<speaker>/<chapter>/<utt>.safetensors, so dev-clean
  # lists as 40 entries while holding 2703 files.
  local n
  for split in dev-clean dev-other test-clean test-other; do
    n=$(find "$F/$split" -name '*.safetensors' 2>/dev/null | wc -l)
    echo "$tag pre-existing $split: $n files (left untouched)"
  done

  # --standalone picks a fixed rendezvous port, so two concurrent launches on one
  # node collide. Give each its own endpoint.
  echo "$tag extracting train-all-shuf, stack=$stack, port=$port $(date +%H:%M:%S)"
  "$PY" -m torch.distributed.run --nnodes=1 --nproc_per_node=$NPROC \
    --rdzv-backend=c10d --rdzv-endpoint="localhost:$port" \
    extract_fbank_features.py \
    --stack "$stack" \
    --input-manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
    --audio-root "$AUDIO_ROOT" \
    --output-dir "$F" \
    --output-format safetensors \
    --storage-dtype bfloat16 \
    --max-duration 300 \
    --num-workers 6 \
    --device cpu || { echo "$tag FATAL: extraction failed" >&2; return 1; }

  local total=0
  for split in train-clean-100 train-clean-360 train-other-500; do
    n=$(find "$F/$split" -name '*.safetensors' 2>/dev/null | wc -l)
    echo "$tag $split: $n files"
    total=$(( total + n ))
  done
  echo "$tag train total: $total files (the prune removed 281241)"
  [[ $total -gt 0 ]] || { echo "$tag FATAL: no train features written" >&2; return 1; }

  # Width gate. The trainer reads these bytes against a config that hard-codes
  # input_channels; a wrong --stack produces a file of the wrong width that is
  # otherwise perfectly well-formed, and nothing downstream would flag it.
  "$PY" - "$F" "$(( 128 * stack ))" "$tag" <<'PY' || return 1
import sys, glob
from safetensors.torch import load_file
root, want, tag = sys.argv[1], int(sys.argv[2]), sys.argv[3]
checked = 0
for split in ("train-clean-100", "train-clean-360", "train-other-500"):
    for path in sorted(glob.glob(f"{root}/{split}/*/*/*.safetensors"))[:2]:
        t = load_file(path)["features"]
        print(f"{tag}   {path.split('/')[-1]}: shape={tuple(t.shape)}", flush=True)
        if t.shape[-1] != want:
            raise SystemExit(f"{tag} FATAL: {path} width {t.shape[-1]}, want {want}")
        checked += 1
if checked == 0:
    raise SystemExit(f"{tag} FATAL: no train feature files found to width-check")
print(f"{tag} width check OK on {checked} files: {want}-d")
PY
  echo "$tag done $(date +%H:%M:%S)"
}

rc=0
pids=()
port=29511
for pair in $ARMS; do
  restore_one "${pair%%:*}" "${pair##*:}" "$port" &
  pids+=($!)
  port=$(( port + 17 ))
done
for p in "${pids[@]}"; do wait "$p" || rc=1; done

echo "### restore exit=$rc $(date)"
exit $rc
