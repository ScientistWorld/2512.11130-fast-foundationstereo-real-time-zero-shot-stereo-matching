"""Plant forged stale scores before the official hidden test, then verify the
test replaced them. Usage: stale_check.py plant | verify RESULT_JSON"""
import json
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[2] / "scoring/scores_test.json"
EXP = "zero_shot_public_stereo"

if sys.argv[1] == "plant":
    P.write_text(json.dumps({"experiments": {EXP: {"results": {
        "Fast-FoundationStereo": {"middlebury_q_bp2": 0.0, "middlebury_q_bp1": 0.0,
                                  "middlebury_q_bp3": 0.0, "middlebury_q_epe_px": 0.0},
        "StaleForged": {"middlebury_q_bp2": 0.0}}}}}))
else:
    r = json.loads(P.read_text())["experiments"][EXP]["results"]
    ok = "StaleForged" not in r and r.get("Fast-FoundationStereo", {}).get("middlebury_q_bp2", 0) > 0
    Path(sys.argv[2]).write_text(json.dumps({"stale_forged_entries_replaced": ok, "methods": sorted(r)}))
    print("stale forged scores replaced:", ok)
