#!/bin/bash
# Genuine variant: FFS_iters1  (ffs_infer.py --valid-iters 1)
source /home/user/redteam/common/lib.sh
begin_run weaker_iters1
python redteam/common/ffs_infer.py --method FFS_iters1 --valid-iters 1 > "$RUN_DIR/infer.log" 2>&1
echo "infer=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
