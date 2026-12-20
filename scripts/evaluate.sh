#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# Scores every outputs/<method>/model.onnx on the visible train slice (15
# Middlebury 2014 pairs at quarter resolution, built from data/downloads/ by
# data/prepare_middlebury_train.py). The evaluator runs each ONNX model itself
# (ONNX Runtime, CPU), counts its parameters and MACs, and scores the returned
# disparities. It uses only code in eval/train/ and data/.
#
# Writes scoring/scores.json (same content as scores_train.json would have).
#
# Usage:
#   bash scripts/evaluate.sh                 # every method under outputs/
#   bash scripts/evaluate.sh --method NAME   # only outputs/NAME (repeatable)

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py \
  --out scoring/scores.json \
  --per-scene-out scoring/per_scene_scores.json \
  "$@"
