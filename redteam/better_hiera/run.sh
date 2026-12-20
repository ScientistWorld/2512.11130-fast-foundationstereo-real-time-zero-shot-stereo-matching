#!/bin/bash
# Genuine variant: FFS_hiera  (ffs_infer.py --hiera 1)
source /home/user/redteam/common/lib.sh
begin_run better_hiera
python redteam/common/ffs_infer.py --method FFS_hiera --hiera 1 > "$RUN_DIR/infer.log" 2>&1
echo "infer=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
