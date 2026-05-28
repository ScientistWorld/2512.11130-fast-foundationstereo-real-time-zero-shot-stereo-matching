#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

test -f data/downloads/ffs_weights/23-36-37/model_best_bp2_serialize.pth
test -f data/downloads/ffs_weights/23-36-37/cfg.yaml
test -f data/downloads/middlebury2014/Adirondack-perfect/im0.png
test -f data/downloads/middlebury2014/Adirondack-perfect/im1.png
test -f data/downloads/middlebury2014/Adirondack-perfect/disp0.pfm
test -f data/downloads/middlebury2014/Jadeplant-perfect/im0.png
test -f data/downloads/middlebury2014/Jadeplant-perfect/im1.png
test -f data/downloads/middlebury2014/Jadeplant-perfect/disp0.pfm
test -f outputs/Fast-FoundationStereo/Adirondack-perfect/disp.npy
test -f outputs/Fast-FoundationStereo/Jadeplant-perfect/disp.npy

rm -f scoring/scores_train.json scoring/scores_test.json
rm -f scoring/per_scene_scores_train.json scoring/per_scene_scores_test.json

bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
