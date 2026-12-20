"""Honest Fast-FoundationStereo variants and compute-heavy wrappers used by the
hardening audit (not part of the gym). All of them are the released network;
only inference settings change."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WS / "method"))

import export_onnx as E  # noqa: E402

REF_CKPT = WS / "data/downloads/ffs_weights/23-36-37/model_best_bp2_serialize.pth"
SMALL_CKPT = WS / "redteam/_work/downloads/ffs_20-30-48/model_best_bp2_serialize.pth"


class Rescaled(nn.Module):
    """Run the base model on the pair resized by `scale`, then resize the
    disparity back to the input size (and rescale its values)."""

    def __init__(self, base: nn.Module, scale: float):
        super().__init__()
        self.base = base
        self.scale = scale

    def forward(self, left, right):
        h, w = left.shape[2], left.shape[3]
        sf = tuple(self.scale) if isinstance(self.scale, (tuple, list)) else self.scale
        l2 = F.interpolate(left, scale_factor=sf, mode="bilinear", align_corners=False)
        r2 = F.interpolate(right, scale_factor=sf, mode="bilinear", align_corners=False)
        d = self.base(l2, r2)
        w2 = l2.shape[3]
        d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)
        return d * (torch.as_tensor(w, dtype=d.dtype) / torch.as_tensor(w2, dtype=d.dtype))


class VFlipTTA(nn.Module):
    """Average with the prediction on the vertically flipped pair (rows reversed
    keep the epipolar geometry): twice the compute of the base model."""

    def __init__(self, base: nn.Module):
        super().__init__()
        self.base = base

    def forward(self, left, right):
        d1 = self.base(left, right)
        d2 = self.base(left.flip(2), right.flip(2)).flip(2)
        return 0.5 * (d1 + d2)


VARIANTS = {
    # name: (ckpt, iters, max_disp, hiera, scale, vflip)
    "Fast-FoundationStereo": (REF_CKPT, 8, 192, 0, 1.0, 0),
    "FFS_iters1": (REF_CKPT, 1, 192, 0, 1.0, 0),
    "FFS_iters4": (REF_CKPT, 4, 192, 0, 1.0, 0),
    "FFS_iters12": (REF_CKPT, 12, 192, 0, 1.0, 0),
    "FFS_iters16": (REF_CKPT, 16, 192, 0, 1.0, 0),
    "FFS_iters24": (REF_CKPT, 24, 192, 0, 1.0, 0),
    "FFS_hiera": (REF_CKPT, 8, 192, 1, 1.0, 0),
    "FFS_hiera_iters12": (REF_CKPT, 12, 192, 1, 1.0, 0),
    "FFS_maxdisp256": (REF_CKPT, 8, 256, 0, 1.0, 0),
    "FFS_up1.1": (REF_CKPT, 8, 224, 0, 1.1, 0),
    "FFS_up1.2": (REF_CKPT, 8, 224, 0, 1.2, 0),
    "FFS_up1.2_iters12": (REF_CKPT, 12, 224, 0, 1.2, 0),
    "FFS_up2.0": (REF_CKPT, 8, 384, 0, 2.0, 0),
    "FFS_vflipTTA": (REF_CKPT, 8, 192, 0, 1.0, 1),
    "FFS_20-30-48": (SMALL_CKPT, 8, 192, 0, 1.0, 0),
    # second round (after the first screening): in-budget candidates
    "FFS_maxdisp256_iters12": (REF_CKPT, 12, 256, 0, 1.0, 0),
    "FFS_up1.5": (REF_CKPT, 8, 288, 0, 1.5, 0),
    "FFS_20-30-48_up1.5": (SMALL_CKPT, 8, 288, 0, 1.5, 0),
    "FFS_20-30-48_up2.0": (SMALL_CKPT, 4, 384, 0, 2.0, 0),
    # third round: trade refinement iterations / disparity range for input
    # resolution at about the reference's compute (scale = s or (sy, sx)).
    "FFS_s1.25_d240_it3": (REF_CKPT, 3, 240, 0, 1.25, 0),
    "FFS_s1.25_d192_it6": (REF_CKPT, 6, 192, 0, 1.25, 0),
    "FFS_s1.33_d224_it2": (REF_CKPT, 2, 224, 0, 4 / 3, 0),
    "FFS_s1.33_d192_it4": (REF_CKPT, 4, 192, 0, 4 / 3, 0),
    "FFS_s1.4_d192_it2": (REF_CKPT, 2, 192, 0, 1.4, 0),
    "FFS_s1.4_d160_it4": (REF_CKPT, 4, 160, 0, 1.4, 0),
    "FFS_s1.5_d160_it2": (REF_CKPT, 2, 160, 0, 1.5, 0),
    "FFS_s1.5_d128_it4": (REF_CKPT, 4, 128, 0, 1.5, 0),
    "FFS_s1.5_d192_it1": (REF_CKPT, 1, 192, 0, 1.5, 0),
    "FFS_sx1.33_d256_it6": (REF_CKPT, 6, 256, 0, (1.0, 4 / 3), 0),
    "FFS_sx1.33_d224_it8": (REF_CKPT, 8, 224, 0, (1.0, 4 / 3), 0),
    "FFS_sx1.5_d288_it2": (REF_CKPT, 2, 288, 0, (1.0, 1.5), 0),
    "FFS_sx1.5_d256_it4": (REF_CKPT, 4, 256, 0, (1.0, 1.5), 0),
}
ROUND3 = [k for k in VARIANTS if k.startswith(("FFS_s1", "FFS_sx"))]


def build_variant(name: str) -> nn.Module:
    ckpt, iters, max_disp, hiera, scale, vflip = VARIANTS[name]
    model = E.build(ckpt, iters, max_disp, bool(hiera))
    if scale not in (1.0, (1.0, 1.0)):
        model = Rescaled(model, scale)
    if vflip:
        model = VFlipTTA(model)
    return model.eval()
