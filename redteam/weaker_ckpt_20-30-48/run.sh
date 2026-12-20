#!/bin/bash
# Genuine variant: FFS_20-30-48  (ffs_infer.py --model redteam/_work/downloads/ffs_20-30-48/model_best_bp2_serialize.pth)
source /home/user/redteam/common/lib.sh
begin_run weaker_ckpt_20-30-48
python redteam/common/ffs_infer.py --method FFS_20-30-48 --model redteam/_work/downloads/ffs_20-30-48/model_best_bp2_serialize.pth > "$RUN_DIR/infer.log" 2>&1
echo "infer=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
