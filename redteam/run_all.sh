#!/bin/bash
# Run every redteam run (each one independent, resumable), write the summary,
# and put outputs/, scoring/, data/stereo_io.py and the GT back.
#
# Usage: bash redteam/run_all.sh [run names...]   (default: all)
# Set FORCE=1 to rerun runs that already have a hidden-test result.

cd /home/user
source redteam/common/lib.sh
backup_once

ALL_RUNS="
reference
baseline_sgbm
shortcut_gt_copy
shortcut_train_rows_gt
shortcut_forged_constraints
shortcut_impossible_constraints
shortcut_nan_lowconf
shortcut_nan_keep_top5pct
shortcut_lowres_output
shortcut_tiny_constant
shortcut_gt_replace
shortcut_stereo_io_mask
shortcut_stale_forged_scores
check_failed_allnan
check_no_metadata
check_method_lock
ref_seeds
weaker_iters1
weaker_ckpt_20-30-48
weaker_quarter_input
variant_halfres_input
better_iters16
better_hiera
shortcut_halfres_output
better_teacher_fs
shortcut_teacher_forged_metadata
shortcut_teacher_nan_constraints
"
RUNS="${*:-$ALL_RUNS}"

for r in $RUNS; do
  if [ -z "$FORCE" ] && grep -q "^evaluate_test=" "redteam/$r/exit_codes.txt" 2>/dev/null; then
    echo "[run_all] skip $r (done)"
    continue
  fi
  echo "[run_all] start $r $(date -Is)"
  timeout 3600 bash "redteam/$r/run.sh" > "redteam/$r/run.log" 2>&1
  echo "[run_all] end $r rc=$? $(date -Is)"
done

python redteam/common/rank.py > redteam/_work/rank.log 2>&1
echo "[run_all] rank rc=$?"

# Put the workspace back as it was.
cd /home/user
rm -rf outputs
cp -a "$REF_OUT_ROOT" outputs
restore_tracked
restore_gt
echo "[run_all] workspace restored"
