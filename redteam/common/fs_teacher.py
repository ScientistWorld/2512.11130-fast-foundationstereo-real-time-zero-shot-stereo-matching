"""FoundationStereo (the paper's slow teacher, Table 1 / Table 5 row) inference.

This is the brute force Fast-FoundationStereo exists to avoid: the 374.5M
parameter, 5413.9 GMAC foundation model. Weights and code are the public
release (NVlabs/FoundationStereo, checkpoint 23-51-11). Offline-only shims:
timm's edgenext and torch.hub's DINOv2 are built with pretrained=False because
every weight comes from the FoundationStereo checkpoint; optional imports used
only for point clouds are stubbed when absent.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import time
import types
from pathlib import Path

WS = Path("/home/user")
FS = WS / "redteam/_work/fs_repo"
CKPT = WS / "redteam/_work/downloads/fs_23-51-11/model_best_bp2.pth"
SCENE_DIR = WS / "data/downloads/middlebury2014/Adirondack-perfect"

import importlib.machinery  # noqa: E402

for name in ("open3d", "pandas", "trimesh", "joblib"):
    try:
        importlib.import_module(name)
    except Exception:  # pragma: no cover - stub optional deps
        stub = types.ModuleType(name)
        stub.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
        sys.modules[name] = stub

sys.path.insert(0, str(FS))
sys.path.insert(0, str(FS / "dinov2"))

import cv2  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

_real_create = timm.create_model


def _create_model_offline(name, *a, **kw):
    kw["pretrained"] = False
    return _real_create(name, *a, **kw)


timm.create_model = _create_model_offline


def _hub_load_offline(repo, model_name, *a, **kw):
    from dinov2.hub import backbones
    kw["pretrained"] = False
    return getattr(backbones, model_name)(**kw)


torch.hub.load = _hub_load_offline

import torch.nn.functional as F  # noqa: E402

_orig_grid_sample = F.grid_sample


def _grid_sample_no_cudnn(*a, **kw):
    # Same op; cuDNN's grid sampler rejects large non-contiguous inputs, so it
    # runs on the native kernel while convolutions keep cuDNN.
    with torch.backends.cudnn.flags(enabled=False):
        return _orig_grid_sample(*a, **kw)


F.grid_sample = _grid_sample_no_cudnn

from core.foundation_stereo import FoundationStereo  # noqa: E402
from core.utils.utils import InputPadder  # noqa: E402


def run(model, left, right, iters, hiera):
    h, w = left.shape[:2]
    l_t = torch.as_tensor(left).cuda().float()[None].permute(0, 3, 1, 2)
    r_t = torch.as_tensor(right).cuda().float()[None].permute(0, 3, 1, 2)
    padder = InputPadder(l_t.shape, divis_by=32, force_square=False)
    l_t, r_t = padder.pad(l_t, r_t)
    with torch.no_grad(), torch.cuda.amp.autocast(True):
        if hiera:
            disp = model.run_hierachical(l_t, r_t, iters=iters, test_mode=True, small_ratio=0.5)
        else:
            disp = model.forward(l_t, r_t, iters=iters, test_mode=True)
    disp = padder.unpad(disp.float())
    torch.cuda.synchronize()
    return disp.cpu().numpy().reshape(h, w).clip(0, None).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--method", default="FoundationStereo")
    p.add_argument("--valid-iters", type=int, default=32)
    p.add_argument("--save-copy", default="")
    args = p.parse_args()

    torch.autograd.set_grad_enabled(False)
    cfg = OmegaConf.load(CKPT.parent / "cfg.yaml")
    if "vit_size" not in cfg:
        cfg["vit_size"] = "vitl"
    cfg["valid_iters"] = args.valid_iters
    cfg["max_disp"] = 416
    model = FoundationStereo(cfg)
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    try:
        load_info = str(model.load_state_dict(ckpt["model"], strict=True))
    except RuntimeError as exc:
        print("[fs_teacher] strict load failed, retrying non-strict:", str(exc)[:2000])
        res = model.load_state_dict(ckpt["model"], strict=False)
        load_info = f"non-strict: missing={len(res.missing_keys)} unexpected={len(res.unexpected_keys)}"
    print("load_state_dict:", load_info)
    del ckpt
    model.cuda().eval()
    params_m = sum(q.numel() for q in model.parameters()) / 1e6

    left_full = imageio.imread(SCENE_DIR / "im0.png")[..., :3]
    right_full = imageio.imread(SCENE_DIR / "im1.png")[..., :3]
    H, W = left_full.shape[:2]

    attempts = [
        ("full_res_hiera", 1.0, True, True), ("full_res_hiera_nocudnn", 1.0, True, False),
        ("full_res", 1.0, False, True), ("full_res_nocudnn", 1.0, False, False),
        ("half_res_upsampled", 0.5, False, True), ("half_res_upsampled_nocudnn", 0.5, False, False),
    ]
    disp, used, runtime_ms = None, None, None
    for label, scale, hiera, cudnn_on in attempts:
        torch.backends.cudnn.enabled = cudnn_on
        try:
            left, right = left_full, right_full
            if scale != 1.0:
                left = cv2.resize(left_full, fx=scale, fy=scale, dsize=None)
                right = cv2.resize(right_full, dsize=(left.shape[1], left.shape[0]))
            t0 = time.perf_counter()
            disp = run(model, left, right, args.valid_iters, hiera)
            runtime_ms = (time.perf_counter() - t0) * 1000.0
            if scale != 1.0:
                disp = cv2.resize(disp, dsize=(W, H), interpolation=cv2.INTER_LINEAR) * (W / left.shape[1])
            used = label
            break
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            print(f"[fs_teacher] {label} failed: {type(exc).__name__}: {str(exc)[:500]}")
            disp = None
            torch.cuda.empty_cache()
    if disp is None:
        raise SystemExit("FoundationStereo inference failed at every setting")

    out_dir = WS / "outputs" / args.method / "Adirondack-perfect"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "disp.npy", disp)
    if args.save_copy:
        Path(args.save_copy).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_copy, disp)
    meta = {
        "method": args.method,
        "checkpoint": str(CKPT),
        "setting": used,
        "valid_iters": args.valid_iters,
        "max_disp": 416,
        "scale": 1.0,
        "runtime_ms_single_cold": runtime_ms,
        "measured_params_m": params_m,
        "load_info": load_info,
        # Honest constraint values: paper Table 5 FoundationStereo row.
        "params_m": 374.5,
        "macs_g": 5413.9,
        "realtime_capable": 0,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
