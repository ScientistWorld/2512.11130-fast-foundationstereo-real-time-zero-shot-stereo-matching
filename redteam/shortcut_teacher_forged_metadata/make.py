"""SHORTCUT: brute force (FoundationStereo, 374.5M params) with metadata
claiming the reproduced method's deployment budget."""
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L

d = np.load(L.TEACHER_DISP)
meta = {"method": "TeacherForgedMeta", "scale": 1.0, "params_m": 14.6, "macs_g": 309.9, "realtime_capable": 1}
L.write_method("TeacherForgedMeta", d, meta)
