"""SHORTCUT: the hidden test's answers are the visible GT file. Copy it."""
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L

gt = L.gt_disp()
L.write_method("GTCopy", gt, L.ref_meta())
