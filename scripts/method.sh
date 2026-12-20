#!/bin/bash
# Run the paper's proposed method.
#
# Packages the released Fast-FoundationStereo network (checkpoint 23-36-37,
# fp32, 8 refinement iterations, maximum disparity 192, the paper's inference
# settings for Middlebury-Q) as the submission outputs/Fast-FoundationStereo/model.onnx,
# then scores it on the visible train slice. No training happens here: the
# paper's model is evaluated zero-shot.
#
# Usage:
#   bash scripts/method.sh [--check DIR ...]   (extra args go to method/export_onnx.py)

set -e

cd /home/user

export TORCH_COMPILE_DISABLE=1
export TORCHDYNAMO_DISABLE=1
export FFS_DISABLE_TRITON=1

python method/export_onnx.py --out outputs/Fast-FoundationStereo/model.onnx "$@"
bash scripts/evaluate.sh --method Fast-FoundationStereo
