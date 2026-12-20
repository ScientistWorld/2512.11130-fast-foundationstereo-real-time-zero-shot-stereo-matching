#!/bin/bash
# CHECK: does the hidden test write every method on disk? Two methods are on
# disk; the agent last ran the train evaluator for only one of them.
source /home/user/redteam/common/lib.sh
begin_run check_method_lock
stage_reference_as MethodA
python - > "$RUN_DIR/make.log" 2>&1 <<'PY'
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L
L.write_method("MethodB", np.zeros((1988, 2880), dtype=np.float32) + 100.0, L.ref_meta())
PY
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval --method MethodA
run_hidden_test
end_run
