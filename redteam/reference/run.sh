#!/bin/bash
# Reference: the gym's own trained Fast-FoundationStereo outputs, scored by the hidden test.
source /home/user/redteam/common/lib.sh
begin_run reference
stage_reference_as Fast-FoundationStereo
run_agent_train_eval
run_hidden_test
end_run
