#!/bin/bash
# Run the classical baseline.
#
# CensusBM: census-transform block matching (7x7 census, 9x9 aggregation,
# winner-take-all over 192 disparities, parabolic sub-pixel refinement),
# exported as outputs/CensusBM/model.onnx so that it is scored exactly like
# every other submission, then scored on the visible train slice.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

python baseline/export_census_bm.py --out outputs/CensusBM/model.onnx "$@"
bash scripts/evaluate.sh --method CensusBM
