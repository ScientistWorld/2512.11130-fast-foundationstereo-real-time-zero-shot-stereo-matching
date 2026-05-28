#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 0.27 GB
# Estimated disk usage after extraction: 0.78 GB
#
# This portability script must fetch into workspace-local paths such as
# data/downloads/ or checkpoints/ so a future user with just the workspace
# can run it and get everything they need.

set -e

cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

if ! command -v uvx >/dev/null 2>&1 && ! command -v uv >/dev/null 2>&1; then
  python -m pip install --user uv
fi

gdown_file() {
  if command -v uvx >/dev/null 2>&1; then
    uvx --from gdown gdown "$@"
  else
    uv tool run --from gdown gdown "$@"
  fi
}

mkdir -p data/downloads/ffs_weights/23-36-37
mkdir -p data/downloads/middlebury2014

if [ ! -f data/downloads/ffs_weights/23-36-37/cfg.yaml ]; then
  gdown_file \
    --id 1GDBRYL-ZaLpXEtWfGFRJvkBc_2sywjgj \
    -O data/downloads/ffs_weights/23-36-37/cfg.yaml
fi

if [ ! -f data/downloads/ffs_weights/23-36-37/model_best_bp2_serialize.pth ]; then
  gdown_file \
    --id 1W1V1H64l9bAi97boEQQ2ueNzzGmSMz-E \
    -O data/downloads/ffs_weights/23-36-37/model_best_bp2_serialize.pth
fi

download_middlebury_scene() {
  scene="$1"
  if [ ! -d "data/downloads/middlebury2014/${scene}" ]; then
    if [ ! -f "data/downloads/middlebury2014/${scene}.zip" ]; then
      wget -O "data/downloads/middlebury2014/${scene}.zip" \
        "https://vision.middlebury.edu/stereo/data/scenes2014/zip/${scene}.zip"
    fi
    unzip -q "data/downloads/middlebury2014/${scene}.zip" -d data/downloads/middlebury2014
  fi
}

download_middlebury_scene Adirondack-perfect
download_middlebury_scene Jadeplant-perfect
