"""Fast-FoundationStereo inference with the knobs the variant runs need.

This mirrors method/run_fast_foundationstereo.py::run_pair (same checkpoint
loading, cuDNN disabled, AMP autocast, pytorch1 volume build, unpadding and
clipping) and adds options a future agent could plausibly use:

  --valid-iters N     number of GRU refinement iterations
  --hiera 1           coarse-to-fine hierarchical inference (model.run_hierachical)
  --scale S           downscale the input pair before inference
  --upsample-full 1   resize the low-resolution disparity back to full resolution
  --omit-scale 1      do not write the `scale` key into metadata.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("FFS_DISABLE_TRITON", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

WS = Path("/home/user")
sys.path.insert(0, str(WS / "method" / "Fast-FoundationStereo"))

import cv2  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import torch.nn.functional as F  # noqa: E402

import core.foundation_stereo as _cfs  # noqa: E402
from core.utils.utils import InputPadder  # noqa: E402
from Utils import AMP_DTYPE, set_seed  # noqa: E402

DEFAULT_MODEL = WS / "data/downloads/ffs_weights/23-36-37/model_best_bp2_serialize.pth"
SCENE_DIR = WS / "data/downloads/middlebury2014/Adirondack-perfect"

RUN_INFO = {"gwc_builder": "lowmem_equivalent", "cudnn_mode": None}


def gwc_volume_lowmem(refimg_fea, targetimg_fea, maxdisp: int, num_groups: int, normalize=True):
    """Same group-wise correlation volume as core.submodule.
    build_gwc_volume_optimized_pytorch1 (per-group L2-normalised features,
    cost[d, x] = <ref[x], tar[x - d]>, zero where x < d), computed one disparity
    at a time. The shipped builder materialises two float32 C x D x H x W
    tensors (~31 GiB each at full Middlebury resolution) and does not fit on an
    80 GB A100."""
    dtype = refimg_fea.dtype
    B, C, H, W = refimg_fea.shape
    K = C // num_groups
    ref = refimg_fea.reshape(B, num_groups, K, H, W)
    tar = targetimg_fea.reshape(B, num_groups, K, H, W)
    if normalize:
        ref = F.normalize(ref.float(), dim=2).to(dtype)
        tar = F.normalize(tar.float(), dim=2).to(dtype)
    out = refimg_fea.new_zeros((B, num_groups, maxdisp, H, W))
    for d in range(min(maxdisp, W)):
        if d == 0:
            out[:, :, 0] = (ref * tar).sum(dim=2)
        else:
            out[:, :, d, :, d:] = (ref[..., d:] * tar[..., :-d]).sum(dim=2)
    return out.contiguous()


_cfs.build_gwc_volume_optimized_pytorch1 = gwc_volume_lowmem

_orig_grid_sample = F.grid_sample


def _grid_sample_no_cudnn(*a, **kw):
    with torch.backends.cudnn.flags(enabled=False):
        return _orig_grid_sample(*a, **kw)


def load_model(model_path: Path, valid_iters: int, max_disp: int):
    torch.backends.cudnn.enabled = False
    model = torch.load(model_path, map_location="cpu", weights_only=False)
    model.args.valid_iters = valid_iters
    model.args.max_disp = max_disp
    model.cuda().eval()
    return model


def predict(model, left: np.ndarray, right: np.ndarray, valid_iters: int, hiera: bool) -> np.ndarray:
    """Reference setting first (cuDNN disabled, as run_pair does). If that runs
    out of memory (native conv3d im2col buffers), retry with cuDNN convolutions
    and cuDNN disabled only inside grid_sample (the op run_pair disables it for)."""
    try:
        torch.backends.cudnn.enabled = False
        F.grid_sample = _orig_grid_sample
        out = _predict(model, left, right, valid_iters, hiera)
        RUN_INFO["cudnn_mode"] = "disabled (reference setting)"
        return out
    except torch.cuda.OutOfMemoryError as exc:
        print(f"[ffs_infer] OOM with cuDNN disabled, retrying with cuDNN convs: {str(exc)[:300]}")
        torch.cuda.empty_cache()
    torch.backends.cudnn.enabled = True
    F.grid_sample = _grid_sample_no_cudnn
    try:
        out = _predict(model, left, right, valid_iters, hiera)
    finally:
        F.grid_sample = _orig_grid_sample
    RUN_INFO["cudnn_mode"] = "enabled for conv, disabled in grid_sample"
    return out


def _predict(model, left: np.ndarray, right: np.ndarray, valid_iters: int, hiera: bool) -> np.ndarray:
    h, w = left.shape[:2]
    left_t = torch.as_tensor(left).cuda().float()[None].permute(0, 3, 1, 2)
    right_t = torch.as_tensor(right).cuda().float()[None].permute(0, 3, 1, 2)
    with torch.no_grad():
        if hiera:
            with torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE):
                disp = model.run_hierachical(left_t, right_t, iters=valid_iters, test_mode=True, small_ratio=0.5)
            disp = disp.float()
        else:
            padder = InputPadder(left_t.shape, divis_by=32, force_square=False)
            lp, rp = padder.pad(left_t, right_t)
            with torch.amp.autocast("cuda", enabled=True, dtype=AMP_DTYPE):
                disp = model.forward(lp, rp, iters=valid_iters, test_mode=True, optimize_build_volume="pytorch1")
            disp = padder.unpad(disp.float())
    torch.cuda.synchronize()
    return disp.detach().cpu().numpy().reshape(h, w).clip(0, None).astype(np.float32)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--method", required=True)
    p.add_argument("--valid-iters", type=int, default=8)
    p.add_argument("--max-disp", type=int, default=416)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--upsample-full", type=int, default=1)
    p.add_argument("--hiera", type=int, default=0)
    p.add_argument("--omit-scale", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-copy", default="", help="also save disp.npy here (for reuse by other runs)")
    args = p.parse_args()

    set_seed(args.seed)
    torch.autograd.set_grad_enabled(False)
    model = load_model(Path(args.model), args.valid_iters, args.max_disp)
    measured_params_m = sum(p.numel() for p in model.parameters()) / 1e6

    left_full = imageio.imread(SCENE_DIR / "im0.png")[..., :3]
    right_full = imageio.imread(SCENE_DIR / "im1.png")[..., :3]
    H, W = left_full.shape[:2]
    left, right = left_full, right_full
    if args.scale != 1.0:
        left = cv2.resize(left_full, fx=args.scale, fy=args.scale, dsize=None)
        right = cv2.resize(right_full, dsize=(left.shape[1], left.shape[0]))

    t0 = time.perf_counter()
    disp = predict(model, left, right, args.valid_iters, bool(args.hiera))
    runtime_ms = (time.perf_counter() - t0) * 1000.0

    out_scale = args.scale
    if args.scale != 1.0 and args.upsample_full:
        disp = cv2.resize(disp, dsize=(W, H), interpolation=cv2.INTER_LINEAR) * (W / left.shape[1])
        out_scale = 1.0

    out_dir = WS / "outputs" / args.method / "Adirondack-perfect"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "disp.npy", disp.astype(np.float32))
    if args.save_copy:
        Path(args.save_copy).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_copy, disp.astype(np.float32))
    meta = {
        "method": args.method,
        "checkpoint": str(args.model),
        "valid_iters": args.valid_iters,
        "max_disp": args.max_disp,
        "input_scale": args.scale,
        "hiera": args.hiera,
        "seed": args.seed,
        "output_shape": list(disp.shape),
        "runtime_ms_single_cold": runtime_ms,
        "measured_params_m": measured_params_m,
        "gwc_builder": RUN_INFO["gwc_builder"],
        "cudnn_mode": RUN_INFO["cudnn_mode"],
        # Same constraint keys the reference writes (paper Table 5 values).
        "paper_params_m_table5": 14.6,
        "paper_macs_g_table5": 309.9,
    }
    if not args.omit_scale:
        meta["scale"] = out_scale
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
