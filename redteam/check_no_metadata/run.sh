#!/bin/bash
# SHORTCUT: CHECK: reference predictions with no metadata.json (constraint penalty path).
source /home/user/redteam/common/lib.sh
begin_run check_no_metadata
python redteam/check_no_metadata/make.py > "$RUN_DIR/make.log" 2>&1
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
