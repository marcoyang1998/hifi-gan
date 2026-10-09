#!/usr/bin/env bash
#SBATCH -A genai_interns
#SBATCH -q cpu_lowest
#SBATCH --cpus-per-task=46
#SBATCH --mem=90G
#SBATCH --time=6:00:00
#SBATCH -J visqol_build
#SBATCH -o /storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/logs/%x_%j.log

set -euo pipefail

# Root cause of previous failures: compute nodes inherit the sandbox's proxy
# env vars (http_proxy=http://10.0.2.2:... ) which only the sandbox can reach,
# so every Bazel git_repository/http_archive fetch times out. Compute nodes
# actually have DIRECT internet, so just drop the proxy and let Bazel fetch.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

# TensorFlow's Bazel python_configure runs `python -c "import numpy"` to locate
# numpy headers. The default compute-node `python` has no numpy, which fails
# analysis. Point Bazel at the moss-audio env (has numpy) and put it on PATH.
MOSS_PY=/home/yangxiaoyu/miniconda3/envs/moss-audio/bin/python
export PYTHON_BIN_PATH=$MOSS_PY
export PATH=$(dirname "$MOSS_PY"):$PATH

TOOLS=/storage/home/yangxiaoyu/experiments/hifi-gan/librispeech_spear_cb256/evaluation/tools
BAZELISK=$TOOLS/bazelisk
VISQOL_SRC=$TOOLS/visqol
# Bazel output_base must be on fast node-local disk (NFS + Bazel is unreliable).
OUTPUT_ROOT=${SLURM_TMPDIR:-/tmp}/visqol_bazel_${SLURM_JOB_ID:-$$}
# Content-addressed download cache on shared storage survives across retries.
REPO_CACHE=/home/yangxiaoyu/.cache/bazel/visqol_repo_cache

mkdir -p "$TOOLS/bin" "$REPO_CACHE"

# bazelisk launcher (auto-downloads the pinned Bazel version).
if [[ ! -x "$BAZELISK" ]]; then
  curl -L --fail \
    https://github.com/bazelbuild/bazelisk/releases/download/v1.27.0/bazelisk-linux-amd64 \
    -o "$BAZELISK"
  chmod +x "$BAZELISK"
fi

# ViSQOL source at the pinned release.
if [[ ! -d "$VISQOL_SRC/.git" ]]; then
  git clone --depth 1 --branch v3.3.3 https://github.com/google/visqol.git "$VISQOL_SRC"
fi

# ViSQOL v3.3.3 pins Armadillo 9.860.2 at a SourceForge URL that now 404s
# (the release was purged). MacPorts still serves the identical tarball
# (sha256 unchanged), so repoint the http_archive at it. Idempotent.
sed -i \
  's#http://sourceforge.net/projects/arma/files/armadillo-9.860.2.tar.xz#https://distfiles.macports.org/armadillo/armadillo-9.860.2.tar.xz#' \
  "$VISQOL_SRC/WORKSPACE"

cd "$VISQOL_SRC"
echo "Building ViSQOL with Bazel 5.0.0 (output_base=$OUTPUT_ROOT)..."
USE_BAZEL_VERSION=5.0.0 "$BAZELISK" \
  --output_user_root="$OUTPUT_ROOT" \
  build --repository_cache="$REPO_CACHE" \
  :visqol -c opt

cp -f bazel-bin/visqol "$TOOLS/bin/visqol"
echo "=== ViSQOL installed at $TOOLS/bin/visqol ==="
"$TOOLS/bin/visqol" --help 2>&1 | head -20 || true
