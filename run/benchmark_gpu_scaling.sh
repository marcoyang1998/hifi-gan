#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q a100_genai_interns_high
#SBATCH -p a100
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:8
#SBATCH --cpus-per-task=64
#SBATCH --mem=400G
#SBATCH --time=2:00:00
#SBATCH -J hfg_gpu_bench
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/gpu_benchmark/logs/%x_%j.log

set -euo pipefail

# Scaling benchmark: identical global batch (16) across 1 / 2 / 8 GPUs, run
# back-to-back on the SAME node so the comparison is free of inter-node
# hardware variance. train.py derives world size from device_count(), so
# CUDA_VISIBLE_DEVICES alone selects the configuration.

REPO=/storage/home/yangxiaoyu/workspace/hifi-gan
PY=/home/yangxiaoyu/miniconda3/envs/encoder/bin/python
BENCH=/storage/home/yangxiaoyu/experiments/hifi-gan/gpu_benchmark
# Reuse the fully extracted + verified cb256 features for a realistic loader.
FEATURES=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_salmonn2_cb256/features
AUDIO_ROOT=/storage/home/yangxiaoyu/datasets/LibriSpeech
MANIFEST_ROOT=/storage/home/yangxiaoyu/workspace/icefall/egs/general_audio_encoder/mtl/data/librispeech
STEPS=400

mkdir -p "$BENCH/logs"
cd "$REPO"

for ngpu in 1 2 8; do
  devices=$(seq -s, 0 $((ngpu - 1)))
  run_dir=$BENCH/run_${ngpu}gpu
  rm -rf "$run_dir"; mkdir -p "$run_dir"
  echo "############ BENCHMARK ${ngpu} GPU (devices=$devices) ############"
  CUDA_VISIBLE_DEVICES=$devices "$PY" train.py \
    --config config_librispeech_salmonn2_cb256_16k.json \
    --input_training_manifest "$MANIFEST_ROOT/librispeech_cuts_train-all-shuf.jsonl.gz" \
    --input_validation_manifest "$MANIFEST_ROOT/librispeech_cuts_dev-clean.jsonl.gz" \
    --audio_root "$AUDIO_ROOT" --input_features_dir "$FEATURES" \
    --training_num_files 20000 --validation_num_files 4 \
    --checkpoint_path "$run_dir" \
    --training_epochs 1000 --max_steps $STEPS \
    --stdout_interval 10 \
    --summary_interval 100000 \
    --checkpoint_interval 100000 \
    --validation_interval 100000 \
    --keep_last_k 1 2>&1 | tee "$BENCH/logs/bench_${ngpu}gpu.txt"
  echo "############ END ${ngpu} GPU ############"
done

echo
echo "================ SCALING SUMMARY ================"
"$PY" - "$BENCH" <<'PY'
import re, sys
from pathlib import Path
bench = Path(sys.argv[1])
# Drop the first 15 samples (150 steps) as warmup; average the steady state.
WARMUP = 15
results = {}
for ngpu in (1, 2, 8):
    path = bench / "logs" / f"bench_{ngpu}gpu.txt"
    vals = [float(m) for m in re.findall(r"s/b : ([\d.]+)", path.read_text())]
    steady = vals[WARMUP:] or vals
    if steady:
        results[ngpu] = sum(steady) / len(steady)
        print(f"{ngpu} GPU: mean s/step = {results[ngpu]:.4f}  "
              f"(per-GPU batch {16 // ngpu}, {len(steady)} steady samples)")
base = results.get(1)
if base:
    print(f"\n{'gpus':>5} {'s/step':>9} {'speedup':>9} {'effic.':>8} "
          f"{'200k h':>8} {'GPU-h':>8}")
    for ngpu, sb in sorted(results.items()):
        hours = sb * 200000 / 3600
        print(f"{ngpu:>5} {sb:>9.4f} {base/sb:>8.2f}x {base/sb/ngpu*100:>7.0f}% "
              f"{hours:>8.1f} {hours*ngpu:>8.1f}")
PY
