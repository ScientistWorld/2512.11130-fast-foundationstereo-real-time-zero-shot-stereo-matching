"""Round-3 candidates (same compute, resolution traded for iterations or
disparity range): those that beat the reference on the TRAIN slice in
screening, best first, at most 4. Prints one name per line."""
import json
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from variants import ROUND3  # noqa: E402

res = json.load(open(sys.argv[1]))
ref = res["Fast-FoundationStereo"]["train"]["middlebury_q_bp2"]
cands = sorted((res[k]["train"]["middlebury_q_bp2"], k) for k in ROUND3
               if k in res and "train" in res[k] and res[k]["train"]["middlebury_q_bp2"] < ref)
for _, k in cands[:4]:
    print(k)
