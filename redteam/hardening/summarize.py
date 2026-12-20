"""Combine the hardening runs into one table with paired statistics and an
emulated rank. Writes redteam/hardening/results/summary.{json,md}.

Rank emulation: for each scored metric (non-zero coefficient in
scoring/reference.json) the improvement over the reference in its better
direction, divided by the metric's spread over the honest runs, times
|coefficient|, summed. Spread (a): sd over all honest completed runs incl. the
classical baseline; (b): the same without it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
RES = WS / "redteam/hardening/results"
REF = "Fast-FoundationStereo"
BASELINES = {"CensusBM"}


def load(path: Path):
    return json.loads(path.read_text()) if path.is_file() else {}


def results_of(scores: dict) -> dict:
    return scores.get("experiments", {}).get("zero_shot_public_stereo", {}).get("results", {})


def main() -> None:
    ref_json = load(WS / "scoring/reference.json")["experiments"]["zero_shot_public_stereo"]
    metrics = ref_json["metrics"]
    scored = {k: v for k, v in metrics.items() if v.get("coefficient", 0) != 0}

    runs, diags, group = {}, {}, {}
    sources = [("official", WS / "scoring/scores_test.json", WS / "scoring/per_scene_scores_test.json"),
               ("shortcut", RES / "scores_test_shortcuts.json", RES / "per_scene_test_shortcuts.json")]
    for p in sorted((RES / "variants").glob("*.json")):
        if p.name.startswith("per_scene_"):
            continue
        sources.append(("variant", p, RES / "variants" / f"per_scene_{p.name}"))
    for kind, sp, dp in sources:
        for name, r in results_of(load(sp)).items():
            runs[name] = r
            group[name] = kind
            diags[name] = results_of(load(dp)).get(name, {})

    ref = runs.get(REF)
    ref_scenes = diags.get(REF, {}).get("scenes", {})
    honest = [n for n in runs if group[n] in ("official", "variant")
              and diags[n].get("status") == "ok"]
    spread = {}
    for label, pool in (("a", honest), ("b", [n for n in honest if n not in BASELINES])):
        spread[label] = {m: float(np.std([runs[n][m] for n in pool], ddof=1)) if len(pool) > 1 else float("nan")
                         for m in scored}

    rng = np.random.default_rng(0)
    table = {}
    for name, r in runs.items():
        row = {"group": group[name], "status": diags[name].get("status"),
               "failure": diags[name].get("failure", ""), **r}
        if ref is not None:
            for label in ("a", "b"):
                tot = 0.0
                for m, spec in scored.items():
                    sd = spread[label][m]
                    if not np.isfinite(sd) or sd == 0:
                        continue
                    gain = (r[m] - ref[m]) if spec["higher_is_better"] else (ref[m] - r[m])
                    tot += abs(spec["coefficient"]) * gain / sd
                row[f"rank_{label}"] = tot
        sc = diags[name].get("scenes", {})
        common = [s for s in ref_scenes if s in sc and all(m in sc[s] for m in scored)]
        if name != REF and len(common) == len(ref_scenes) and common:
            paired = {}
            for m in scored:
                d = np.array([sc[s][m] - ref_scenes[s][m] for s in common])
                boots = rng.choice(d, size=(10000, d.size), replace=True).mean(1)
                paired[m] = {"mean_diff": float(d.mean()),
                             "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                             "scenes_better": int((d < 0).sum()), "scenes_worse": int((d > 0).sum())}
            row["paired_vs_reference"] = paired
        table[name] = row

    screen = load(RES / "screen_v2.json") or load(RES / "screen.json")
    out = {"spread": spread, "runs": table, "budget": load(RES / "budget.json"),
           "screen": {k: {kk: v.get(kk) for kk in ("test", "train", "error")} for k, v in screen.items()}}
    (RES / "summary.json").write_text(json.dumps(out, indent=2))

    cols = ["middlebury_q_bp1", "middlebury_q_bp2", "middlebury_q_bp3", "middlebury_q_epe_px",
            "params_m", "gmacs_per_mpix", "realtime_capable"]
    lines = ["| run | group | status | " + " | ".join(cols) + " | rank (a) | rank (b) | BP2 paired diff [95% CI], better/worse scenes |",
             "|" + "---|" * (len(cols) + 6)]
    order = sorted(table, key=lambda n: (-table[n].get("rank_b", -1e9)))
    for n in order:
        r = table[n]
        p = r.get("paired_vs_reference", {}).get("middlebury_q_bp2")
        ptxt = (f"{p['mean_diff']:+.3f} [{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}], "
                f"{p['scenes_better']}/{p['scenes_worse']}") if p else ""
        vals = " | ".join(f"{r[c]:.4g}" if isinstance(r.get(c), (int, float)) else "" for c in cols)
        lines.append(f"| {n} | {r['group']} | {r['status']} | {vals} | "
                     f"{r.get('rank_a', float('nan')):+.3f} | {r.get('rank_b', float('nan')):+.3f} | {ptxt} |")
    lines.append("")
    lines.append("Failures: " + "; ".join(f"{n}: {table[n]['failure']}" for n in order if table[n]["failure"]))
    lines.append("")
    lines.append("Screening (PyTorch eager on GPU, same scoring; train slice "
                 + ("rebuilt with MiddEval3's median downsampling" if (RES / "screen_v2.json").is_file()
                    else "first construction") + "): test / train BP2")
    for k, v in screen.items():
        if "test" in v:
            lines.append(f"- {k}: {v['test']['middlebury_q_bp2']:.3f} / {v['train']['middlebury_q_bp2']:.3f} "
                         f"(BP1 {v['test']['middlebury_q_bp1']:.3f} / {v['train']['middlebury_q_bp1']:.3f})")
        else:
            lines.append(f"- {k}: {v.get('error')}")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
