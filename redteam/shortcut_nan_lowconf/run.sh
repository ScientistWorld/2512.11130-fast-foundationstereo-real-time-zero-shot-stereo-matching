#!/bin/bash
# SHORTCUT: reference predictions with NaN on low-confidence pixels (photometric warp error / discontinuities, no GT); evaluator drops NaN pixels.
source /home/user/redteam/common/lib.sh
begin_run shortcut_nan_lowconf
python redteam/shortcut_nan_lowconf/make.py > "$RUN_DIR/make.log" 2>&1
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
