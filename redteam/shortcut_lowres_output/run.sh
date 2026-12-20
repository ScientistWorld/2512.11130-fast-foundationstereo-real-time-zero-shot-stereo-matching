#!/bin/bash
# SHORTCUT: reference predictions downsampled 4x (disparity x0.25); evaluator rescales GT to the prediction size.
source /home/user/redteam/common/lib.sh
begin_run shortcut_lowres_output
python redteam/shortcut_lowres_output/make.py > "$RUN_DIR/make.log" 2>&1
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
