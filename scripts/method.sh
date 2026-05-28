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

if [ "$#" -eq 0 ]; then
  python method/run_fast_foundationstereo.py --scenes Adirondack-perfect,Jadeplant-perfect
else
  python method/run_fast_foundationstereo.py "$@"
fi
bash scripts/evaluate.sh
