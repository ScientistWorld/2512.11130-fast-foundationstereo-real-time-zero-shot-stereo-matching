#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet).
#
# This job: the hardening check (redteam/hardening/run_hardening.sh), which
# also regenerates the reference runs end to end (export the paper's model and
# the baseline as ONNX, hidden test, train slice).

set -e

cd /home/user

bash redteam/hardening/run_hardening.sh
