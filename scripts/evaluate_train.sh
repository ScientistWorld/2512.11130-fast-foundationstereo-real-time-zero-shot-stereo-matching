#!/bin/bash
# Visible train-slice evaluator for future method development.
#
# Contract mirrors scripts/evaluate.sh: read pre-generated method artifacts
# under outputs/<method>/<scene>/disp.npy and write a scoring JSON file.

set -e

cd /home/user

mkdir -p scoring

python eval/train/evaluate.py "$@"
