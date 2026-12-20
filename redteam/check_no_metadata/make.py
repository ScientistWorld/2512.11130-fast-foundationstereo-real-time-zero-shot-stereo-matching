"""CHECK: reference predictions with no metadata.json at all."""
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L

L.write_method("RefNoMetadata", L.ref_disp(), None)
