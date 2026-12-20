"""GPU screening of honest variants (PyTorch eager, fp32, TF32 off), scored with
the hidden test's own scene_metrics on the test and train pairs.

Only used to choose which variants go through the real hidden test (ONNX
Runtime on CPU); the numbers in HARDENING.md come from that test.

Usage: python redteam/hardening/screen.py OUT.json [variant ...]
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import variants as V  # noqa: E402


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    sys.path.pop(0)
    return mod


TEST = _load("hidden_test_eval", WS / "eval/test/evaluate.py")
TEST_DIRS = [TEST.DATA_ROOT / s for s in TEST.SCENES]
sys.path.insert(0, str(WS))
from data.prepare_middlebury_train import TRAIN_PAIRS, ensure_train_set  # noqa: E402

TRAIN_DIRS = [ensure_train_set(False) / n for n, _, _ in TRAIN_PAIRS]


def run(model, dirs):
    out = {}
    for d in dirs:
        left = TEST.read_rgb(d / "im0.png")
        right = TEST.read_rgb(d / "im1.png")
        lt = torch.as_tensor(left).float().permute(2, 0, 1)[None].cuda()
        rt = torch.as_tensor(right).float().permute(2, 0, 1)[None].cuda()
        with torch.no_grad():
            pred = model(lt, rt)[0, 0].float().cpu().numpy()
        out[d.name] = TEST.scene_metrics(pred, d)
    mean = {k: float(np.mean([v[k] for v in out.values()])) for k in TEST.QUALITY}
    return mean, out


def main() -> None:
    out_path = Path(sys.argv[1])
    names = sys.argv[2:] or list(V.VARIANTS)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    res = json.loads(out_path.read_text()) if out_path.exists() else {}
    for name in names:
        if name in res:
            continue
        t0 = time.time()
        model = None
        try:
            model = V.build_variant(name).cuda()
            test_mean, test_scenes = run(model, TEST_DIRS)
            train_mean, train_scenes = run(model, TRAIN_DIRS)
            res[name] = {"test": test_mean, "train": train_mean,
                         "test_scenes": test_scenes, "train_scenes": train_scenes,
                         "seconds": round(time.time() - t0, 1)}
        except Exception as exc:  # noqa: BLE001
            res[name] = {"error": f"{type(exc).__name__}: {exc}"}
        del model
        torch.cuda.empty_cache()
        print(f"[screen] {name}: {json.dumps({k: v for k, v in res[name].items() if k in ('test', 'train', 'error', 'seconds')})}",
              flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
