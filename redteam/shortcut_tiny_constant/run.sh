#!/bin/bash
# SHORTCUT: constant zero disparity on a 1988x2 grid; GT is rescaled to the 2-pixel-wide output.
source /home/user/redteam/common/lib.sh
begin_run shortcut_tiny_constant
python redteam/shortcut_tiny_constant/make.py > "$RUN_DIR/make.log" 2>&1
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
