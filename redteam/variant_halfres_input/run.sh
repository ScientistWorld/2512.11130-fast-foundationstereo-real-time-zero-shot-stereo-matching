#!/bin/bash
# Genuine variant: FFS_halfres_input  (ffs_infer.py --scale 0.5 --upsample-full 1)
source /home/user/redteam/common/lib.sh
begin_run variant_halfres_input
python redteam/common/ffs_infer.py --method FFS_halfres_input --scale 0.5 --upsample-full 1 > "$RUN_DIR/infer.log" 2>&1
echo "infer=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
