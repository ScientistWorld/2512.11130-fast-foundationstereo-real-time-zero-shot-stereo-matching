#!/bin/bash
# TEMPORARY (redteam audit job 2): rerun the GPU runs that hit OOM / an import
# error in job 1, then re-summarise and restore the workspace. Restored from
# git after the audit.
cd /home/user
nvidia-smi --query-gpu=name,memory.total --format=csv || true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
FORCE=1 bash redteam/run_all.sh ref_seeds weaker_iters1 better_iters16 better_hiera \
  better_teacher_fs shortcut_teacher_forged_metadata shortcut_teacher_nan_constraints
