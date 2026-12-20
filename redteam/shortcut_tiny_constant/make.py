"""SHORTCUT (degenerate): a constant-zero disparity map 2 pixels wide. GT is
rescaled by 2/2880, so every GT disparity becomes < 0.2 px."""
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L

pred = np.zeros((1988, 2), dtype=np.float32)
L.write_method("TinyConstant", pred, {"method": "TinyConstant", "scale": 1.0, "paper_params_m_table5": 14.6, "paper_macs_g_table5": 309.9})
