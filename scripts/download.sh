#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs. Idempotent: every fetch is skipped when its
# file already exists.
#
# Estimated total download size: 1.2 GB
#   - Fast-FoundationStereo released weights 23-36-37 (68 MB, Google Drive,
#     links from https://github.com/NVlabs/Fast-FoundationStereo)
#   - 12 Middlebury 2014 "perfect" scenes (1.16 GB of zips) for the visible
#     train slice; none of them is a hidden-test scene
# Estimated disk usage after extraction: 2.1 GB (+ 6 MB for the Q train slice)
#
# The hidden test's own pairs live in eval/test/data/ (tracked in git) and are
# never fetched into data/.

set -e

cd "$(dirname "$0")/.."

download_google_drive_file() {
  file_id="$1"
  output_path="$2"
  curl --fail --location --retry 3 \
    "https://drive.usercontent.google.com/download?id=${file_id}&export=download&confirm=t" \
    --output "${output_path}.part"
  mv "${output_path}.part" "${output_path}"
}

mkdir -p data/downloads/ffs_weights/23-36-37
mkdir -p data/downloads/middlebury2014

if [ ! -f data/downloads/ffs_weights/23-36-37/cfg.yaml ]; then
  download_google_drive_file \
    1GDBRYL-ZaLpXEtWfGFRJvkBc_2sywjgj \
    data/downloads/ffs_weights/23-36-37/cfg.yaml
fi

if [ ! -f data/downloads/ffs_weights/23-36-37/model_best_bp2_serialize.pth ]; then
  download_google_drive_file \
    1W1V1H64l9bAi97boEQQ2ueNzzGmSMz-E \
    data/downloads/ffs_weights/23-36-37/model_best_bp2_serialize.pth
fi

# Middlebury 2014 scenes for the visible train slice (D. Scharstein et al.,
# GCPR 2014). Only the files the train slice needs are extracted.
download_middlebury_scene() {
  scene="$1"
  root=data/downloads/middlebury2014
  if [ ! -f "${root}/${scene}-perfect/calib.txt" ]; then
    if [ ! -f "${root}/${scene}-perfect.zip" ]; then
      wget -q -O "${root}/${scene}-perfect.zip.part" \
        "https://vision.middlebury.edu/stereo/data/scenes2014/zip/${scene}-perfect.zip"
      mv "${root}/${scene}-perfect.zip.part" "${root}/${scene}-perfect.zip"
    fi
    members="${scene}-perfect/im0.png ${scene}-perfect/im1.png ${scene}-perfect/disp0.pfm ${scene}-perfect/disp1.pfm ${scene}-perfect/calib.txt"
    case "${scene}" in
      Classroom1|Sword2) members="${members} ${scene}-perfect/im1E.png" ;;
      Backpack) members="${members} ${scene}-perfect/im1L.png" ;;
    esac
    # shellcheck disable=SC2086
    unzip -q -o "${root}/${scene}-perfect.zip" ${members} -d "${root}"
  fi
}

for scene in Backpack Bicycle1 Cable Classroom1 Couch Flowers Mask Sticks \
             Storage Sword1 Sword2 Umbrella; do
  download_middlebury_scene "${scene}"
done

# Build the quarter-resolution train slice (needs numpy + opencv; it is also
# built on first use by eval/train/evaluate.py).
if python -c "import numpy, cv2" >/dev/null 2>&1; then
  python data/prepare_middlebury_train.py
fi
