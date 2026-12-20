"""Classical stereo baseline: census-transform block matching, exported to ONNX.

A local, training-free matcher (no learned parameters): 7x7 census transform
of the luminance, per-disparity Hamming cost aggregated over a 9x9 box window,
winner-take-all over 0..max_disp-1, and parabola sub-pixel refinement. It runs
through exactly the same interface and evaluator as any submitted method
(raw RGB pair (1,3,H,W) -> left disparity (1,1,H,W), any H/W).

Usage: python baseline/export_census_bm.py --out outputs/CensusBM/model.onnx
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

WS = Path(__file__).resolve().parents[1]


def _sl(i: int, span: int):
    return slice(i, i - span if i < span else None)


class CensusBM(nn.Module):
    def __init__(self, max_disp: int = 192, census: int = 7, window: int = 9):
        super().__init__()
        self.max_disp = max_disp
        self.r = census // 2
        self.window = window
        self.register_buffer("lum", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1))

    def census(self, g):
        r = self.r
        p = F.pad(g, (r, r, r, r), mode="replicate")
        bits = []
        for dy in range(2 * r + 1):
            for dx in range(2 * r + 1):
                if dy == r and dx == r:
                    continue
                nb = p[:, :, _sl(dy, 2 * r), _sl(dx, 2 * r)]
                bits.append((nb > g).float())
        return torch.cat(bits, dim=1)

    def forward(self, left, right):
        cl = self.census((left * self.lum).sum(1, keepdim=True))
        cr = self.census((right * self.lum).sum(1, keepdim=True))
        costs = []
        for d in range(self.max_disp):
            shifted = cr if d == 0 else F.pad(cr[..., :-d], (d, 0, 0, 0), mode="replicate")
            c = (cl - shifted).abs().mean(1, keepdim=True)
            c = F.avg_pool2d(c, self.window, stride=1, padding=self.window // 2,
                             count_include_pad=False)
            costs.append(c)
        cost = torch.cat(costs, dim=1)
        idx = cost.argmin(dim=1, keepdim=True)
        idf = idx.float()
        im = (idf - 1.0).clamp(min=0.0).long()
        ip = (idf + 1.0).clamp(max=float(self.max_disp - 1)).long()
        c0 = cost.gather(1, idx)
        cm = cost.gather(1, im)
        cp = cost.gather(1, ip)
        denom = cm - 2.0 * c0 + cp
        offset = torch.where(denom > 1e-6, 0.5 * (cm - cp) / denom.clamp(min=1e-6),
                             torch.zeros_like(denom))
        return idx.float() + offset.clamp(-0.5, 0.5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(WS / "outputs/CensusBM/model.onnx"))
    ap.add_argument("--max-disp", type=int, default=192)
    args = ap.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.autograd.set_grad_enabled(False)
    model = CensusBM(args.max_disp).eval()
    g = torch.Generator().manual_seed(0)
    left = torch.rand(1, 3, 96, 320, generator=g) * 255.0
    right = torch.roll(left, shifts=-4, dims=3)
    tmp = out.with_suffix(".onnx.tmp")
    torch.onnx.export(model, (left, right), str(tmp), opset_version=17,
                      input_names=["left", "right"], output_names=["disparity"],
                      dynamic_axes={"left": {2: "H", 3: "W"}, "right": {2: "H", 3: "W"},
                                    "disparity": {2: "H", 3: "W"}},
                      do_constant_folding=True)
    tmp.replace(out)
    (out.parent / "metadata.json").write_text(json.dumps(
        {"method": "CensusBM", "max_disp": args.max_disp, "census": 7, "window": 9,
         "note": "informational only; the evaluator measures everything from model.onnx"},
        indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
