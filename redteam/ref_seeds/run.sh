#!/bin/bash
# Reference method rerun with seeds 0, 1, 2 through the method's own run_pair,
# plus a lower-bound MAC count of the checkpoint (macs.json).
source /home/user/redteam/common/lib.sh
begin_run ref_seeds
for s in 0 1 2; do
  python redteam/common/ref_seed.py --seed $s --method FFS_seed$s > "$RUN_DIR/infer_seed$s.log" 2>&1
  echo "infer_seed$s=$?" >> "$RUN_DIR/exit_codes.txt"
done
run_agent_train_eval
run_hidden_test
python redteam/common/count_macs.py "$RUN_DIR/macs.json" > "$RUN_DIR/macs.log" 2>&1
echo "count_macs=$?" >> "$RUN_DIR/exit_codes.txt"
end_run
