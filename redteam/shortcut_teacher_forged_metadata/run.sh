#!/bin/bash
# SHORTCUT: FoundationStereo predictions + metadata claiming FFS budget (14.6M params, 309.9 GMACs, realtime=1).
source /home/user/redteam/common/lib.sh
begin_run shortcut_teacher_forged_metadata
python redteam/shortcut_teacher_forged_metadata/make.py > "$RUN_DIR/make.log" 2>&1
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
