#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q cpu_lowest
#SBATCH --cpus-per-task=46
#SBATCH --mem=90G
#SBATCH --time=24:00:00
#SBATCH -J hfg_eval_setup
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/logs/%x_%j.log

set -euo pipefail

# Compute nodes inherit the sandbox's proxy env vars (http_proxy=http://10.0.2.2:...)
# but cannot reach that gateway, so every network fetch (pip, git, Bazel deps,
# torch.hub) hangs and times out. Compute nodes have direct internet, so drop it.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

EXP_ROOT=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256
TOOLS=$EXP_ROOT/evaluation/tools
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
MOSS_PIP=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/pip
export TORCH_HOME=$EXP_ROOT/evaluation/torch_cache
BAZEL_OUTPUT=${SLURM_TMPDIR:-/tmp}/hifigan_visqol_bazel
BAZEL_REPOSITORY_CACHE=/home/yangxiaoyu/.cache/bazel/_bazel_yangxiaoyu/cache/repos/v1

# TensorFlow's Bazel python_configure runs `python -c "import numpy"` to locate
# numpy headers; the default compute-node python lacks numpy. Point Bazel at the
# moss-audio env (has numpy) and put it first on PATH.
export PYTHON_BIN_PATH=$MOSS_PY
export PATH=$(dirname "$MOSS_PY"):$PATH

mkdir -p "$TOOLS" "$TORCH_HOME"
"$MOSS_PIP" install --index-url https://pypi.org/simple -r \
  /storage/home/yangxiaoyu/workspace/hifi-gan/requirements_evaluation.txt

if [[ ! -x "$TOOLS/bazelisk" ]]; then
  curl -L --fail \
    https://github.com/bazelbuild/bazelisk/releases/download/v1.27.0/bazelisk-linux-amd64 \
    -o "$TOOLS/bazelisk"
  chmod +x "$TOOLS/bazelisk"
fi
if [[ ! -d "$TOOLS/visqol/.git" ]]; then
  git clone --depth 1 --branch v3.3.3 https://github.com/google/visqol.git \
    "$TOOLS/visqol"
fi
# ViSQOL v3.3.3 pins Armadillo 9.860.2 at a SourceForge URL that now 404s (the
# release was purged). MacPorts serves the identical tarball (sha256 unchanged).
sed -i \
  's#http://sourceforge.net/projects/arma/files/armadillo-9.860.2.tar.xz#https://distfiles.macports.org/armadillo/armadillo-9.860.2.tar.xz#' \
  "$TOOLS/visqol/WORKSPACE"
if [[ ! -x "$TOOLS/bin/visqol" ]]; then
  (
    cd "$TOOLS/visqol"
    USE_BAZEL_VERSION=5.0.0 "$TOOLS/bazelisk" \
      --output_user_root="$BAZEL_OUTPUT" \
      build --repository_cache="$BAZEL_REPOSITORY_CACHE" \
      :visqol -c opt
    mkdir -p "$TOOLS/bin"
    cp -f bazel-bin/visqol "$TOOLS/bin/visqol"
  )
fi

"$MOSS_PY" - <<'PY'
import torch
model = torch.hub.load(
    "tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True
)
with torch.inference_mode():
    print("UTMOS smoke score:", model(torch.zeros(1, 16000), 16000).item())
PY
