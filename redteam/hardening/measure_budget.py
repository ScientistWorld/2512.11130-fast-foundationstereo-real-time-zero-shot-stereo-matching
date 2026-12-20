"""Measure the reference model with the evaluator's own counter and fix the
compute budget at 1.5x its MACs per megapixel (rounded up to 50 G).

Also: determinism of a rerun, and the MACs at 640x480 (the resolution the
official repository profiles at) for comparison with the paper's 309.9 G.

Usage: python redteam/hardening/measure_budget.py REF_ONNX OUT_JSON
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
RUNNERS = [WS / "eval/test/onnx_runner.py", WS / "eval/train/onnx_runner.py"]
FACTOR = 1.5


def load_runner():
    spec = importlib.util.spec_from_file_location("onnx_runner_probe", RUNNERS[1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def probe_profile(ref: Path, scene: Path, dump: Path) -> None:
    """Keep a few raw ONNX Runtime profile events (format check)."""
    import cv2
    import onnxruntime as ort

    left = cv2.imread(str(scene / "im0.png"))[:128, :256, ::-1].astype(np.float32)
    right = cv2.imread(str(scene / "im1.png"))[:128, :256, ::-1].astype(np.float32)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.enable_profiling = True
    so.intra_op_num_threads = 1
    so.add_session_config_entry("session.disable_prepacking", "1")
    so.profile_file_prefix = str(dump.parent / "probe")
    sess = ort.InferenceSession(str(ref), sess_options=so, providers=["CPUExecutionProvider"])
    sess.run(None, {"left": left.transpose(2, 0, 1)[None].copy(),
                    "right": right.transpose(2, 0, 1)[None].copy()})
    prof = Path(sess.end_profiling())
    events = json.loads(prof.read_text())
    nodes = [e for e in events if e.get("cat") == "Node"]
    sample = {"ort_version": ort.__version__, "n_events": len(events), "n_node_events": len(nodes),
              "first_node_events": nodes[:6],
              "conv_event": next((e for e in nodes if e.get("args", {}).get("op_name") == "Conv"
                                  and str(e.get("name", "")).endswith("_kernel_time")), None)}
    dump.write_text(json.dumps(sample, indent=2))
    prof.unlink()


def main() -> None:
    ref, out = Path(sys.argv[1]), Path(sys.argv[2])
    R = load_runner()
    sys.path.insert(0, str(WS))
    from data.prepare_middlebury_train import TRAIN_PAIRS, ensure_train_set
    import cv2

    root = ensure_train_set(False)
    try:
        probe_profile(ref, root / TRAIN_PAIRS[0][0], out.parent / "profile_sample.json")
    except Exception as exc:  # noqa: BLE001 - e.g. a fixed-size graph
        print(f"profile probe skipped: {exc}", flush=True)
    model = R.OnnxStereoModel(ref)
    threads = R.available_threads()
    res = {"params": model.params, "threads": threads, "n_nodes": len(model.node_info),
           "op_counts": model.op_counts, "pairs": {}}
    names = [n for n, _, _ in TRAIN_PAIRS][:3]
    first_pred = None
    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            left = cv2.imread(str(root / n / "im0.png"))[..., ::-1].copy()
            right = cv2.imread(str(root / n / "im1.png"))[..., ::-1].copy()
            pred, macs, counted, hw = model.run_pair(left, right, Path(tmp), threads)
            mpix = left.shape[0] * left.shape[1] / 1e6
            res["pairs"][n] = {"hw": list(left.shape[:2]), "gmacs": macs / 1e9,
                               "gmacs_per_mpix": macs / 1e9 / mpix, "counted_nodes": counted}
            if first_pred is None:
                first_pred = (n, left, right, pred)
            print(json.dumps({n: res["pairs"][n]}), flush=True)
        n, left, right, pred = first_pred
        pred2, macs2, _, _ = model.run_pair(left, right, Path(tmp), threads)
        res["rerun_identical"] = bool(np.array_equal(pred, pred2))
        res["rerun_max_abs_diff"] = float(np.abs(pred - pred2).max())
        l6 = cv2.resize(left, (640, 480), interpolation=cv2.INTER_AREA)
        r6 = cv2.resize(right, (640, 480), interpolation=cv2.INTER_AREA)
        _, macs6, _, _ = model.run_pair(l6, r6, Path(tmp), threads)
        res["gmacs_at_640x480"] = macs6 / 1e9
    # The evaluator's budget is total MACs / total megapixels over a slice.
    ref_rate = (sum(p["gmacs"] for p in res["pairs"].values())
                / sum(p["hw"][0] * p["hw"][1] / 1e6 for p in res["pairs"].values()))
    res["reference_gmacs_per_mpix_pairs_max"] = max(p["gmacs_per_mpix"] for p in res["pairs"].values())
    budget = math.ceil(FACTOR * ref_rate / 50.0) * 50.0
    res["reference_gmacs_per_mpix"] = ref_rate
    res["budget_gmacs_per_mpix"] = budget
    for path in RUNNERS:
        text = path.read_text()
        new = re.sub(r"^MAC_BUDGET_G_PER_MPIX = [0-9.eE+]+$", f"MAC_BUDGET_G_PER_MPIX = {budget:.1f}",
                     text, count=1, flags=re.M)
        if new == text and f"MAC_BUDGET_G_PER_MPIX = {budget:.1f}" not in text:
            raise SystemExit(f"could not set the budget in {path}")
        path.write_text(new)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "op_counts"}, indent=2))


if __name__ == "__main__":
    main()
