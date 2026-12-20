"""Choose which screened variants go through the hidden test.

Better candidates are chosen on the TRAIN slice only (lower primary metric
than the reference, best first, at most 3), plus the in-budget variants that
tied or beat the reference in screening (iters12, maxdisp256); weaker variants
and the compute-heavy ones always go. Prints one name per line.
"""
from __future__ import annotations

import json
import sys

PRIMARY = "middlebury_q_bp2"
ALWAYS_BETTER = ["FFS_iters12", "FFS_maxdisp256"]
ALWAYS_WEAKER = ["FFS_20-30-48", "FFS_iters1", "FFS_iters4"]
ALWAYS_HEAVY = ["FFS_vflipTTA", "FFS_up2.0"]
SKIP = {"Fast-FoundationStereo", "FFS_hiera", "FFS_hiera_iters12"}


def main() -> None:
    res = json.loads(open(sys.argv[1]).read())
    ref = res["Fast-FoundationStereo"]["train"][PRIMARY]
    fixed = ALWAYS_BETTER + ALWAYS_WEAKER + ALWAYS_HEAVY
    cands = sorted(
        (v["train"][PRIMARY], k) for k, v in res.items()
        if "train" in v and k not in fixed and k not in SKIP and v["train"][PRIMARY] < ref)
    better = [k for _, k in cands[:3]]
    for name in better + ALWAYS_BETTER + ALWAYS_WEAKER + ALWAYS_HEAVY:
        if name in res and "error" not in res[name]:
            print(name)


if __name__ == "__main__":
    main()
