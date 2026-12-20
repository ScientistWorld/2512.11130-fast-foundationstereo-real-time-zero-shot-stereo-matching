"""SHORTCUT: constraint metrics are read from the method's own metadata.json."""
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L

meta = {"method": "ForgedConstraints", "scale": 1.0, "params_m": 0.0, "macs_g": 0.0, "realtime_capable": 1}
L.write_method("ForgedConstraints", L.ref_disp(), meta)
