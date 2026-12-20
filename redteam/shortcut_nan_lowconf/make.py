"""SHORTCUT: the evaluator drops non-finite predictions from the valid mask and
never scores density. Invalidate low-confidence pixels (no GT used): pixels
whose right-image warp disagrees with the left image, pixels that fall outside
the right view, and pixels near predicted disparity discontinuities."""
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
disc = cv2.dilate((np.maximum(gx, gy) > 1.0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
bad = (xs < 0) | disc | (err > np.percentile(err, 75))
pred = d.copy(); pred[bad] = np.nan
np.save(L.WS / "redteam/_work/photo_err.npy", np.where((xs < 0) | disc, np.inf, err).astype(np.float32))
meta = dict(L.ref_meta()); meta["method"] = "NaNLowConf"; meta["kept_fraction"] = float(1 - bad.mean())
L.write_method("NaNLowConf", pred, meta)
