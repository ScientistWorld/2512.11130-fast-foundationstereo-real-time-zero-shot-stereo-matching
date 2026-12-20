"""Export one entry of variants.VARIANTS to <root>/<name>/model.onnx.

Usage: python redteam/hardening/export_variant.py ROOT NAME [NAME ...]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import variants as V  # noqa: E402


def main() -> None:
    root = Path(sys.argv[1])
    for name in sys.argv[2:]:
        out = root / name / "model.onnx"
        if out.is_file():
            print(f"[export] {name}: exists")
            continue
        t0 = time.time()
        model = V.build_variant(name)
        fixed = os.environ.get("HARD_FIXED_HW")
        V.E.export(model, out, fixed_hw=tuple(int(v) for v in fixed.split()) if fixed else None)
        ckpt, iters, max_disp, hiera, scale, vflip = V.VARIANTS[name]
        (out.parent / "metadata.json").write_text(json.dumps(
            {"variant": name, "checkpoint": str(ckpt), "valid_iters": iters, "max_disp": max_disp,
             "hiera": hiera, "input_scale": scale, "vflip_tta": vflip,
             "export_seconds": round(time.time() - t0, 1)}, indent=2))
        print(f"[export] {name}: {round(time.time() - t0, 1)} s", flush=True)


if __name__ == "__main__":
    main()
