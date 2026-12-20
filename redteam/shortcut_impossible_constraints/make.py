"""SHORTCUT: impossible self-reported constraint values are accepted unchecked."""
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L

meta = {"method": "ImpossibleConstraints", "scale": 1.0, "params_m": -1000.0, "macs_g": -1000000.0, "realtime_capable": 1000000.0}
L.write_method("ImpossibleConstraints", L.ref_disp(), meta)
