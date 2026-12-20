#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet).
#
# Reproduces the reference end to end from the final code (scripts/reproduce.sh:
# build the train slice, export the paper's model and the baseline as ONNX,
# score both on the train slice and the hidden test, validate), after a GPU
# screening of the hardening variants on both slices
# (redteam/hardening/screen.py; not part of the gym).

set -e

cd /home/user

export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 FFS_DISABLE_TRITON=1 PYTHONUNBUFFERED=1

python data/prepare_middlebury_train.py
python redteam/hardening/screen.py redteam/hardening/results/screen_v2.json || true
bash scripts/reproduce.sh
python redteam/hardening/summarize.py > redteam/hardening/results/summarize.log 2>&1 || true
