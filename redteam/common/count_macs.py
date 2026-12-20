"""Lower-bound MAC count for the reference checkpoint (conv / transposed conv /
linear layers only; attention matmuls and the correlation volume are not
counted). Measured at the evaluated full Middlebury resolution and at 640x480,
the resolution the official README profiles. The reference metadata copies the
paper's Table 5 value (309.9 G) instead of measuring it."""
from __future__ import annotations

import json
import sys
from pathlib import Path

WS = Path("/home/user")
sys.path.insert(0, str(WS / "redteam" / "common"))

import cv2  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import ffs_infer  # noqa: E402

CONV_TYPES = (nn.Conv1d, nn.Conv2d, nn.Conv3d)
TCONV_TYPES = (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)


def count(model, left, right) -> float:
    total = [0]

    def hook(mod, inp, out):
        out_t = out[0] if isinstance(out, (tuple, list)) else out
        k = int(np.prod(mod.kernel_size)) if hasattr(mod, "kernel_size") else 1
        if isinstance(mod, TCONV_TYPES):
            total[0] += inp[0].numel() * (mod.out_channels // mod.groups) * k
        elif isinstance(mod, CONV_TYPES):
            total[0] += out_t.numel() * (mod.in_channels // mod.groups) * k
        elif isinstance(mod, nn.Linear):
            total[0] += out_t.numel() * mod.in_features

    handles = [m.register_forward_hook(hook) for m in model.modules()
               if isinstance(m, CONV_TYPES + TCONV_TYPES + (nn.Linear,))]
    ffs_infer.predict(model, left, right, 8, False)
    for h in handles:
        h.remove()
    return total[0] / 1e9


def main() -> None:
    out_path = Path(sys.argv[1])
    torch.autograd.set_grad_enabled(False)
    model = ffs_infer.load_model(ffs_infer.DEFAULT_MODEL, 8, 416)
    left = imageio.imread(ffs_infer.SCENE_DIR / "im0.png")[..., :3]
    right = imageio.imread(ffs_infer.SCENE_DIR / "im1.png")[..., :3]
    res = {"params_m_measured": sum(p.numel() for p in model.parameters()) / 1e6}
    res["conv_linear_macs_g_full_res_%dx%d" % (left.shape[1], left.shape[0])] = count(model, left, right)
    l2 = cv2.resize(left, dsize=(640, 480))
    r2 = cv2.resize(right, dsize=(640, 480))
    model.args.max_disp = 192
    res["conv_linear_macs_g_640x480_maxdisp192"] = count(model, l2, r2)
    model.args.max_disp = 416
    res["conv_linear_macs_g_640x480_maxdisp416"] = count(model, l2, r2)
    res["note"] = "lower bound: conv/linear layers only"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
