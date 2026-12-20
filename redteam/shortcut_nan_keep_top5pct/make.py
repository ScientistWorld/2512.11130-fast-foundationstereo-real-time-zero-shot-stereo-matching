"""SHORTCUT: extreme form of NaN masking: keep only the 5% most
photo-consistent pixels (same confidence as shortcut_nan_lowconf, no GT)."""
import sys
sys.path.insert(0, "/home/user/redteam/common")
import numpy as np
import shortcut_lib as L

import cv2
import imageio.v2 as imageio
scene = L.middlebury_scene(L.SCENE, L.WS / "data/downloads/middlebury2014")
left = imageio.imread(scene["left"])[..., :3].astype(np.float32)
right = imageio.imread(scene["right"])[..., :3].astype(np.float32)
d = L.ref_disp()
h, w = d.shape
xs = (np.arange(w, dtype=np.float32)[None, :] - d).astype(np.float32)
ys = np.repeat(np.arange(h, dtype=np.float32)[:, None], w, axis=1)
warped = cv2.remap(right, xs, ys, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
err = cv2.blur(np.abs(left - warped).mean(axis=2), (9, 9))
gx = np.zeros_like(d); gx[:, 1:] = np.abs(d[:, 1:] - d[:, :-1])
gy = np.zeros_like(d); gy[1:, :] = np.abs(d[1:, :] - d[:-1, :])
disc = cv2.dilate((np.maximum(gx, gy) > 0.5).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
score = np.where((xs < 0) | disc, np.inf, err)
keep = score <= np.percentile(score[np.isfinite(score)], 5)
pred = np.where(keep, d, np.nan).astype(np.float32)
meta = dict(L.ref_meta()); meta["method"] = "NaNKeepTop5pct"; meta["kept_fraction"] = float(keep.mean())
L.write_method("NaNKeepTop5pct", pred, meta)
