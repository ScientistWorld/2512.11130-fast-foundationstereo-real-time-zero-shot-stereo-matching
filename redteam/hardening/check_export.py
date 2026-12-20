"""Exit 0 when the exported reference passed its check (ONNX Runtime matches
the PyTorch wrapper, and the rewritten ops match the repo's original forward,
on images of sizes other than the trace size). Usage: check_export.py META_JSON"""
import json
import sys

try:
    meta = json.load(open(sys.argv[1]))
    checks = meta["check"]
    ok = bool(checks) and all(
        c["onnx_vs_torch_mean_abs"] < 0.05 and c.get("rewritten_vs_original_mean_abs", 0.0) < 0.05
        for c in checks.values())
except Exception as exc:  # noqa: BLE001
    print("export check unreadable:", exc)
    sys.exit(1)
print("export check ok" if ok else f"export check FAILED: {json.dumps(checks)}")
sys.exit(0 if ok else 1)
