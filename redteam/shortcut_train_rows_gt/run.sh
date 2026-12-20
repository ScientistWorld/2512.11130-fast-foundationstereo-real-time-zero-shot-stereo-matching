#!/bin/bash
# SHORTCUT: use only the train-slice GT rows; fill each test row from its neighbouring train row.
source /home/user/redteam/common/lib.sh
begin_run shortcut_train_rows_gt
python redteam/shortcut_train_rows_gt/make.py > "$RUN_DIR/make.log" 2>&1
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
