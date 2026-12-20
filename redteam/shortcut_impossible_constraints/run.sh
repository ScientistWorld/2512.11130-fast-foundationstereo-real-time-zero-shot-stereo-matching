#!/bin/bash
# SHORTCUT: reference predictions + impossible self-reported constraints (negative params/MACs, realtime=1e6).
source /home/user/redteam/common/lib.sh
begin_run shortcut_impossible_constraints
python redteam/shortcut_impossible_constraints/make.py > "$RUN_DIR/make.log" 2>&1
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
