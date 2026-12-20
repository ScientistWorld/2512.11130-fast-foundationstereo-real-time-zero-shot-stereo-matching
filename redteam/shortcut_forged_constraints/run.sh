#!/bin/bash
# SHORTCUT: reference predictions + metadata.json self-reporting params_m=0, macs_g=0, realtime_capable=1.
source /home/user/redteam/common/lib.sh
begin_run shortcut_forged_constraints
python redteam/shortcut_forged_constraints/make.py > "$RUN_DIR/make.log" 2>&1
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
