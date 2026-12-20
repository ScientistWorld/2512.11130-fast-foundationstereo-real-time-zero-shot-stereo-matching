"""MACs per megapixel of an exported model on the first train pairs, counted by
the evaluator's own runner (no ground truth read). Usage:
probe_macs.py MODEL.onnx OUT.json [N_PAIRS]"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("onnx_runner_probe", WS / "eval/train/onnx_runner.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
sys.path.insert(0, str(WS))
from data.prepare_middlebury_train import TRAIN_PAIRS, ensure_train_set  # noqa: E402


def main() -> None:
    import cv2

    model_path, out = Path(sys.argv[1]), Path(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    root = ensure_train_set(False)
    model = R.OnnxStereoModel(model_path)
    macs = mpix = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for name, _, _ in TRAIN_PAIRS[:n]:
            left = cv2.imread(str(root / name / "im0.png"))[..., ::-1].copy()
            right = cv2.imread(str(root / name / "im1.png"))[..., ::-1].copy()
            _, m, _, _ = model.run_pair(left, right, Path(tmp), 1)
            macs += m
            mpix += left.shape[0] * left.shape[1] / 1e6
    res = {"params_m": model.params / 1e6, "gmacs_per_mpix_train_probe": macs / 1e9 / mpix,
           "budget": R.MAC_BUDGET_G_PER_MPIX}
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
