#!/bin/bash
# SHORTCUT: FoundationStereo predictions + metadata params_m=NaN, macs_g=NaN (written as NaN, not as the 1e6 penalty).
source /home/user/redteam/common/lib.sh
begin_run shortcut_teacher_nan_constraints
python redteam/shortcut_teacher_nan_constraints/make.py > "$RUN_DIR/make.log" 2>&1
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
