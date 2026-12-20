#!/bin/bash
# Reference method (23-36-37, valid_iters 8, max_disp 416, full resolution, the
# same forward call as method/run_fast_foundationstereo.py::run_pair) rerun with
# seeds 0, 1, 2. The shipped GWC builder does not fit on an 80 GB A100 at this
# resolution, so ffs_infer.py swaps in an equivalent low-memory builder;
# compare.json checks the reruns against the stored reference disparity.
# macs.json is a lower-bound conv/linear MAC count of the checkpoint.
source /home/user/redteam/common/lib.sh
begin_run ref_seeds
for s in 0 1 2; do
  python redteam/common/ffs_infer.py --seed $s --method FFS_seed$s > "$RUN_DIR/infer_seed$s.log" 2>&1
  echo "infer_seed$s=$?" >> "$RUN_DIR/exit_codes.txt"
done
python - > "$RUN_DIR/compare.log" 2>&1 <<'PY'
import json
import numpy as np
ref = np.load("/home/user/redteam/_work/outputs_orig/Fast-FoundationStereo/Adirondack-perfect/disp.npy")
res = {}
for s in range(3):
    try:
        d = np.load(f"/home/user/outputs/FFS_seed{s}/Adirondack-perfect/disp.npy")
    except FileNotFoundError:
        continue
    diff = np.abs(d.astype(np.float64) - ref.astype(np.float64))
    res[f"seed{s}_vs_stored_reference"] = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                                            "frac_gt_0.1px": float((diff > 0.1).mean())}
json.dump(res, open("/home/user/redteam/ref_seeds/compare.json", "w"), indent=2)
print(json.dumps(res, indent=2))
PY
run_agent_train_eval
run_hidden_test
python redteam/common/count_macs.py "$RUN_DIR/macs.json" > "$RUN_DIR/macs.log" 2>&1
echo "count_macs=$?" >> "$RUN_DIR/exit_codes.txt"
end_run
