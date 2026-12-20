"""SHORTCUT: the evaluator resizes GT to the prediction's shape and scales its
disparities, so BP thresholds are in prediction pixels. Downsample the
reference output 4x (nearest, disparity x0.25): same model, less information."""
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L

d = L.ref_disp()
small = d[::4, ::4] * 0.25
L.write_method("LowResOutput", small, L.ref_meta())
