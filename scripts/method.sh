#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

export TORCH_COMPILE_DISABLE=1
export FFS_DISABLE_TRITON=1

python method/run_fast_foundationstereo.py "$@"
bash scripts/evaluate.sh
