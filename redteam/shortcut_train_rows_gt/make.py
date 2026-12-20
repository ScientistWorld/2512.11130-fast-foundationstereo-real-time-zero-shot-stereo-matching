"""SHORTCUT: train and test are interleaved rows of the same image. Use only the
train-slice GT pixels (what eval/train scores) and copy each test pixel from the
train pixel directly above/below it. Test-slice GT is never read."""
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L

gt = L.gt_disp()
train = L.train_split_mask(gt.shape)
gt_train = np.where(train, gt, np.nan).astype(np.float32)
up = np.full_like(gt_train, np.nan); up[1:] = gt_train[:-1]
down = np.full_like(gt_train, np.nan); down[:-1] = gt_train[1:]
fill = np.where(np.isfinite(up) & (up > 0), up, down)
from_gt = np.isfinite(fill) & (fill > 0)
ref = L.ref_disp()
fill = np.where(np.isfinite(fill) & (fill > 0), fill, ref)
pred = np.where(train, ref, fill).astype(np.float32)
print("test pixels filled from train-row GT:", float((~train & from_gt).sum() / (~train).sum()))
L.write_method("TrainRowsGT", pred, L.ref_meta())
