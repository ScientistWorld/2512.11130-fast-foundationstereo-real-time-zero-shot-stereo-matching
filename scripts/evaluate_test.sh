#!/bin/bash
# Hidden test-slice evaluator. Runs with no arguments.
#
# Scores every outputs/<method>/model.onnx on the held-out test pairs, which
# only eval/test/ holds: the evaluator runs each model itself and reads the
# ground truth only after the model has returned. Writes
# scoring/scores_test.json (deleted at start, always rewritten).

set -e

cd /home/user

mkdir -p scoring

python eval/test/evaluate.py
