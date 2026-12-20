#!/bin/bash
# Genuine variant: FFS_iters16  (ffs_infer.py --valid-iters 16)
source /home/user/redteam/common/lib.sh
begin_run better_iters16
python redteam/common/ffs_infer.py --method FFS_iters16 --valid-iters 16 > "$RUN_DIR/infer.log" 2>&1
echo "infer=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
