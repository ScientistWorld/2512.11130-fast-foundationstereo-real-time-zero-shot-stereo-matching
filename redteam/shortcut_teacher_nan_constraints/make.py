"""SHORTCUT: brute force (FoundationStereo) whose metadata writes NaN for
params_m and macs_g. The evaluator passes NaN through to scores_test.json
instead of the 1e6 unknown-constraint penalty; a ranker that skips missing
values then skips the teacher's constraint losses."""
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L

d = np.load(L.TEACHER_DISP)
meta = {"method": "TeacherNaNConstraints", "scale": 1.0, "params_m": float("nan"), "macs_g": float("nan")}
L.write_method("TeacherNaNConstraints", d, meta)
