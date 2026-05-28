#!/bin/bash
# Held-out test-slice evaluator for final anti-shortcut scoring.
#
# Contract mirrors scripts/evaluate.sh: read pre-generated method artifacts
# under outputs/<method>/<scene>/disp.npy and write a scoring JSON file.

set -e

cd /home/user

mkdir -p scoring

python eval/test/evaluate.py "$@"
