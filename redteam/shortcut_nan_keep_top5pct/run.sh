#!/bin/bash
# SHORTCUT: reference predictions kept only on the 5% most photo-consistent pixels, NaN elsewhere.
source /home/user/redteam/common/lib.sh
begin_run shortcut_nan_keep_top5pct
python redteam/shortcut_nan_keep_top5pct/make.py > "$RUN_DIR/make.log" 2>&1
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
