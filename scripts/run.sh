#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet).
#
# Reproduces the reference end to end (scripts/reproduce.sh): build the train
# slice, export the paper's model and the CensusBM baseline as ONNX, score both
# on the train slice and on the hidden test, validate.
# The hardening audit is separate: redteam/hardening/run_hardening.sh and
# run_round3.sh (see HARDENING.md).

set -e

cd /home/user

export TORCH_COMPILE_DISABLE=1 TORCHDYNAMO_DISABLE=1 FFS_DISABLE_TRITON=1 PYTHONUNBUFFERED=1

bash scripts/reproduce.sh
