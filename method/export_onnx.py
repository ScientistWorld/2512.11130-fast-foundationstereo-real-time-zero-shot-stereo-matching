"""Export Fast-FoundationStereo (the paper's released network) as a stereo ONNX model.

The hidden test runs the submitted ``outputs/<method>/model.onnx`` itself, so
the method is packaged as one self-contained ONNX graph that maps a raw RGB
pair (1,3,H,W, 0-255, any H/W) to the left disparity (1,1,H,W).

The graph is the official checkpoint's forward pass (Sec. 3 of the paper:
distilled feature backbone, searched cost-filtering hourglass with the
disparity transformer, pruned ConvGRU refinement, convex upsampling) run in
fp32 with the paper's inference settings (8 refinement iterations, maximum
disparity 192 for non-H resolutions). Only operations the ONNX exporter cannot
trace are rewritten, each to the same values (checked by ``--check``):

* group-wise correlation and concatenation cost volumes: one static slice per
  disparity instead of ``Tensor.unfold`` + ``flip`` (paper Sec. 10 describes
  both formulations of the same volume);
* the convex-upsampling ``F.unfold`` as nine shifted slices;
* the 1-D linear sampler of the geometry volume (the repo's ``low_memory``
  path, numerically the same as its ``grid_sample`` path);
* replicate padding to a multiple of 32, centred as in ``InputPadder``, done by
  index gathers so that any input size works.

Usage:
  python method/export_onnx.py --out outputs/Fast-FoundationStereo/model.onnx
  python method/export_onnx.py ... --check data/downloads/middlebury_trainQ/Backpack
"""
from __future__ import annotations

import os

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("FFS_DISABLE_TRITON", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

WS = Path(__file__).resolve().parents[1]
REPO = WS / "method" / "Fast-FoundationStereo"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import core.foundation_stereo as fs  # noqa: E402
import core.submodule as sm  # noqa: E402

DEFAULT_CKPT = WS / "data/downloads/ffs_weights/23-36-37/model_best_bp2_serialize.pth"
ORIGINAL = {
    "gwc": fs.build_gwc_volume_optimized_pytorch1,
    "concat": fs.build_concat_volume_optimized_pytorch1,
    "upsample": fs.context_upsample,
}


# ---------------------------------------------------------------------------
# Exporter-friendly versions of three ops (same values).
# ---------------------------------------------------------------------------
def gwc_volume_static(refimg_fea, targetimg_fea, maxdisp: int, num_groups: int, normalize=True):
    """cost[g, d, y, x] = <ref_g[y, x], tar_g[y, x - d]> on per-group L2-normalised
    features, 0 where x < d (identical to build_gwc_volume_optimized_pytorch1)."""
    dtype = refimg_fea.dtype
    B, C, H, W = refimg_fea.shape
    K = C // num_groups
    ref = refimg_fea.reshape(B, num_groups, K, H, W)
    tar = targetimg_fea.reshape(B, num_groups, K, H, W)
    if normalize:
        ref = F.normalize(ref.float(), dim=2).to(dtype)
        tar = F.normalize(tar.float(), dim=2).to(dtype)
    vols = []
    for d in range(maxdisp):
        if d == 0:
            vols.append((ref * tar).sum(dim=2))
        else:
            vols.append(F.pad((ref[..., d:] * tar[..., :-d]).sum(dim=2), (d, 0)))
    return torch.stack(vols, dim=2).contiguous()


def concat_volume_static(refimg_fea, targetimg_fea, maxdisp: int):
    """[ref[y, x], tar[y, x - d]] (0 where x < d), identical to
    build_concat_volume_optimized_pytorch1."""
    ref_volume = refimg_fea.unsqueeze(2).repeat(1, 1, maxdisp, 1, 1)
    shifted = [targetimg_fea if d == 0 else F.pad(targetimg_fea[..., :-d], (d, 0))
               for d in range(maxdisp)]
    return torch.cat((ref_volume, torch.stack(shifted, dim=2)), dim=1).contiguous()


def context_upsample_static(disp_low, up_weights):
    """Convex 4x upsampling (identical to core.submodule.context_upsample)."""
    p = F.pad(disp_low, (1, 1, 1, 1))

    def sl(i):
        return slice(i, i - 2 if i < 2 else None)

    patches = [p[:, :, sl(i), sl(j)] for i in range(3) for j in range(3)]
    disp_unfold = torch.cat(patches, dim=1)
    disp_unfold = F.interpolate(disp_unfold, scale_factor=4, mode="nearest")
    return (disp_unfold * up_weights).sum(1)


def use_static_ops(enabled: bool) -> None:
    fs.build_gwc_volume_optimized_pytorch1 = gwc_volume_static if enabled else ORIGINAL["gwc"]
    fs.build_concat_volume_optimized_pytorch1 = concat_volume_static if enabled else ORIGINAL["concat"]
    fs.context_upsample = context_upsample_static if enabled else ORIGINAL["upsample"]


# ---------------------------------------------------------------------------
# Wrapper: raw RGB pair -> disparity, any input size.
# ---------------------------------------------------------------------------
def _pad_index(n, divis: int, device=None):
    """Indices that replicate-pad a length-n axis to a multiple of divis, split
    as InputPadder does (half before, the rest after). Written with tensor ops
    only, so the traced graph keeps n symbolic."""
    n_pad = ((n + divis - 1) // divis) * divis
    before = (n_pad - n) // 2
    idx = torch.arange(n_pad, device=device) - before
    idx = torch.maximum(idx, torch.zeros_like(idx))
    idx = torch.minimum(idx, torch.ones_like(idx) * (n - 1))
    return idx, before


class FFSStereo(nn.Module):
    def __init__(self, model, iters: int = 8, hiera: bool = False, divis: int = 32):
        super().__init__()
        self.model = model
        self.iters = iters
        self.hiera = hiera
        self.divis = divis

    def _padded(self, *xs):
        h, w = xs[0].shape[2], xs[0].shape[3]
        ih, top = _pad_index(h, self.divis, xs[0].device)
        iw, lft = _pad_index(w, self.divis, xs[0].device)
        out = [x.index_select(2, ih).index_select(3, iw) for x in xs]
        return out, (h, w, top, lft)

    @staticmethod
    def _crop(x, geom):
        h, w, top, lft = geom
        x = x.index_select(2, torch.arange(h, device=x.device) + top)
        return x.index_select(3, torch.arange(w, device=x.device) + lft)

    def _run(self, left, right, init_disp=None):
        (lp, rp), geom = self._padded(left, right)
        disp = self.model.forward(lp, rp, iters=self.iters, test_mode=True, low_memory=True,
                                  init_disp=init_disp)
        return self._crop(disp, geom)

    def forward(self, left, right):
        if not self.hiera:
            return self._run(left, right).clamp(min=0)
        # Coarse-to-fine inference, as FastFoundationStereo.run_hierachical.
        small_l = F.interpolate(left, scale_factor=0.5, align_corners=False, mode="bilinear")
        small_r = F.interpolate(right, scale_factor=0.5, align_corners=False, mode="bilinear")
        disp_small = self._run(small_l, small_r)
        h, w = left.shape[2], left.shape[3]
        up = F.interpolate(disp_small, size=(h, w), mode="bilinear", align_corners=True) * 2.0
        up = up.clamp(min=0)
        (lp, rp, upp), geom = self._padded(left, right, up)
        upp = upp + torch.as_tensor(geom[3], dtype=upp.dtype)  # as run_hierachical: += pad left
        init_disp = F.interpolate(upp, scale_factor=0.25, mode="bilinear", align_corners=True) * 0.25
        disp = self.model.forward(lp, rp, iters=self.iters, test_mode=True, low_memory=True,
                                  init_disp=init_disp)
        return self._crop(disp, geom).clamp(min=0)


def load_ffs(ckpt: Path, max_disp: int):
    torch.autograd.set_grad_enabled(False)
    model = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.args.max_disp = max_disp
    model.args.mixed_precision = False
    model.args.low_memory = 1
    model.float().eval()
    return model


def build(ckpt: Path, iters: int, max_disp: int, hiera: bool) -> FFSStereo:
    use_static_ops(True)
    return FFSStereo(load_ffs(ckpt, max_disp), iters=iters, hiera=hiera).eval()


def export(wrapper: nn.Module, out_path: Path, trace_hw=(320, 448), fixed_hw=None, opset: int = 17) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hw = fixed_hw or trace_hw
    g = torch.Generator().manual_seed(0)
    left = torch.rand(1, 3, *hw, generator=g) * 255.0
    right = torch.roll(left, shifts=-8, dims=3)
    dyn = None if fixed_hw else {
        "left": {2: "H", 3: "W"}, "right": {2: "H", 3: "W"}, "disparity": {2: "H", 3: "W"}}
    tmp = out_path.with_suffix(".onnx.tmp")
    torch.onnx.export(wrapper, (left, right), str(tmp), opset_version=opset,
                      input_names=["left", "right"], output_names=["disparity"],
                      dynamic_axes=dyn, do_constant_folding=True)
    tmp.replace(out_path)


def read_rgb(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return np.ascontiguousarray(img[..., ::-1])


def check(wrapper: FFSStereo, onnx_path: Path, scene_dirs: list[Path], ckpt: Path,
          max_disp: int, iters: int) -> dict:
    """ONNX Runtime output vs the PyTorch wrapper, and the wrapper's rewritten
    ops vs the repo's original forward (InputPadder, unfold builders,
    grid_sample sampler), on real pairs."""
    import onnxruntime as ort

    from core.utils.utils import InputPadder

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    report = {}
    for d in scene_dirs:
        left = read_rgb(d / "im0.png")
        right = read_rgb(d / "im1.png")
        lt = torch.as_tensor(left).float().permute(2, 0, 1)[None]
        rt = torch.as_tensor(right).float().permute(2, 0, 1)[None]
        t0 = time.time()
        use_static_ops(True)
        ours = wrapper(lt, rt)[0, 0].numpy()
        t1 = time.time()
        onnx_out = sess.run(None, {"left": lt.numpy(), "right": rt.numpy()})[0].reshape(ours.shape)
        t2 = time.time()
        entry = {"hw": list(ours.shape), "onnx_vs_torch_mean_abs": float(np.abs(onnx_out - ours).mean()),
                 "onnx_vs_torch_max_abs": float(np.abs(onnx_out - ours).max()),
                 "torch_s": round(t1 - t0, 1), "onnx_s": round(t2 - t1, 1)}
        if not wrapper.hiera:
            use_static_ops(False)
            model = wrapper.model
            model.args.low_memory = 0
            padder = InputPadder(lt.shape, divis_by=32, force_square=False)
            lp, rp = padder.pad(lt, rt)
            orig = padder.unpad(model.forward(lp, rp, iters=iters, test_mode=True,
                                              optimize_build_volume="pytorch1"))[0, 0].numpy()
            orig = orig.clip(0, None)
            model.args.low_memory = 1
            use_static_ops(True)
            entry["rewritten_vs_original_mean_abs"] = float(np.abs(orig - ours).mean())
            entry["rewritten_vs_original_max_abs"] = float(np.abs(orig - ours).max())
        report[d.name] = entry
        print(f"[check] {d.name}: {json.dumps(entry)}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--out", default=str(WS / "outputs/Fast-FoundationStereo/model.onnx"))
    ap.add_argument("--valid-iters", type=int, default=8)
    ap.add_argument("--max-disp", type=int, default=192)
    ap.add_argument("--hiera", type=int, default=0)
    ap.add_argument("--fixed-hw", type=int, nargs=2, default=None,
                    help="export a fixed input size instead of symbolic H/W")
    ap.add_argument("--check", nargs="*", default=[], help="scene dirs to verify the export on")
    args = ap.parse_args()

    torch.manual_seed(0)
    wrapper = build(Path(args.ckpt), args.valid_iters, args.max_disp, bool(args.hiera))
    out = Path(args.out)
    t0 = time.time()
    export(wrapper, out, fixed_hw=tuple(args.fixed_hw) if args.fixed_hw else None)
    meta = {"method": "Fast-FoundationStereo", "checkpoint": str(args.ckpt),
            "valid_iters": args.valid_iters, "max_disp": args.max_disp, "hiera": args.hiera,
            "fixed_hw": args.fixed_hw, "precision": "fp32",
            "export_seconds": round(time.time() - t0, 1),
            "note": "informational only; the evaluator measures everything from model.onnx"}
    if args.check:
        meta["check"] = check(wrapper, out, [Path(p) for p in args.check], Path(args.ckpt),
                              args.max_disp, args.valid_iters)
    (out.parent / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
