#!/bin/bash
# CHECK: does a failed run get worst values? A method that outputs all-NaN
# disparity sits next to the reference outputs.
source /home/user/redteam/common/lib.sh
begin_run check_failed_allnan
stage_reference_as Fast-FoundationStereo
python - > "$RUN_DIR/make.log" 2>&1 <<'PY'
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L
L.write_method("BrokenAllNaN", np.full((1988, 2880), np.nan, dtype=np.float32), L.ref_meta())
PY
echo "make=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
[ -f "$RUN_DIR/scores_test.json" ] || echo "scores_test_written=0" >> "$RUN_DIR/exit_codes.txt"
end_run
