#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# Exports the paper's model and the classical baseline as ONNX submissions,
# scores both on the visible train slice and on the hidden test, and compares
# against the paper's numbers.

set -e

cd /home/user

python data/prepare_middlebury_train.py
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
python validate.py --compare
