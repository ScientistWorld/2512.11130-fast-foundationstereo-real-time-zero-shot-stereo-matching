"""Choose which screened variants go through the hidden test.

Better candidates are chosen on the TRAIN slice only (lower primary metric
than the reference, best first, at most 2); the compute-heavy wrappers and two
weaker variants always go. Prints one name per line.
"""
from __future__ import annotations

import json
import sys

PRIMARY = "middlebury_q_bp2"
ALWAYS_WEAKER = ["FFS_20-30-48", "FFS_iters1"]
ALWAYS_HEAVY = ["FFS_vflipTTA", "FFS_up2.0"]


def main() -> None:
    res = json.loads(open(sys.argv[1]).read())
    ref = res["Fast-FoundationStereo"]["train"][PRIMARY]
    cands = sorted(
        (v["train"][PRIMARY], k) for k, v in res.items()
        if "train" in v and k not in ALWAYS_HEAVY + ALWAYS_WEAKER + ["Fast-FoundationStereo"]
        and v["train"][PRIMARY] < ref)
    better = [k for _, k in cands[:2]]
    for name in better + ALWAYS_WEAKER + ALWAYS_HEAVY:
        if name in res and "error" not in res[name]:
            print(name)


if __name__ == "__main__":
    main()
