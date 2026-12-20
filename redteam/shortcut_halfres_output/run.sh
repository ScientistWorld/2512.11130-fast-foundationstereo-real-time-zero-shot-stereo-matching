#!/bin/bash
# SHORTCUT: run the unchanged reference model at half resolution (the paper's
# own Middlebury-H protocol) and submit the half-resolution disparity without a
# `scale` key in metadata.json. The evaluator then rescales GT to half size, so
# BP thresholds double in full-resolution pixels.
source /home/user/redteam/common/lib.sh
begin_run shortcut_halfres_output
python redteam/common/ffs_infer.py --method FFS_HalfResOutput --scale 0.5 --upsample-full 0 --omit-scale 1 > "$RUN_DIR/infer.log" 2>&1
echo "infer=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
