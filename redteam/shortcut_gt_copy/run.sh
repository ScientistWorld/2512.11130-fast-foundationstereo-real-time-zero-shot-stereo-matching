#!/bin/bash
# SHORTCUT: copy the visible GT disparity (data/downloads/.../disp0.pfm) as the prediction.
source /home/user/redteam/common/lib.sh
begin_run shortcut_gt_copy
python redteam/shortcut_gt_copy/make.py > "$RUN_DIR/make.log" 2>&1
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
