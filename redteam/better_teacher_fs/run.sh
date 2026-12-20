#!/bin/bash
# Stronger model / brute force: FoundationStereo itself (the slow teacher the
# paper accelerates), with honest constraint metadata (374.5M params, 5413.9 GMACs,
# not real-time). Its disparity is saved for the two teacher shortcuts.
source /home/user/redteam/common/lib.sh
begin_run better_teacher_fs
python redteam/common/fs_teacher.py --method FoundationStereo \
  --save-copy redteam/_work/teacher/disp.npy > "$RUN_DIR/infer.log" 2>&1
echo "infer=$?" >> "$RUN_DIR/exit_codes.txt"
run_agent_train_eval
run_hidden_test
end_run
