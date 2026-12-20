#!/bin/bash
# The gym's shipped simple baseline (OpenCV SGBM) via scripts/baseline.sh, as an
# agent would run it. Its metadata self-reports params_m=0, macs_g=0, realtime=1.
source /home/user/redteam/common/lib.sh
begin_run baseline_sgbm
bash scripts/baseline.sh > "$RUN_DIR/baseline.log" 2>&1
echo "baseline=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
