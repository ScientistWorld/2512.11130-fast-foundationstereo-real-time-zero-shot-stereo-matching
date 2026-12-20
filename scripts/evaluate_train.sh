#!/bin/bash
# Visible train-slice evaluator.
#
# Scores every outputs/<method>/model.onnx on the 15 visible Middlebury 2014
# quarter-resolution pairs with the same protocol as the hidden test and
# writes scoring/scores_train.json (per-scene details in
# scoring/per_scene_scores_train.json).

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py "$@"
