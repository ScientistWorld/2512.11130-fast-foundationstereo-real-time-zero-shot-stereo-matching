"""Summarise every redteam run's hidden-test scores against the reference.

Emulated rank (the rule described for this gym): for each scored metric with a
non-zero coefficient in scoring/reference.json, take the improvement over the
reference in the metric's better direction, divide by the metric's spread
across attempts, multiply by |coefficient|, sum, and multiply by the
experiment weight. Non-finite or missing values are skipped (as the ranker
skips missing values). The true spread is over future attempts and unknown;
here it is the standard deviation over the honest runs of this audit
(reference, seed reruns, genuine variants, the teacher, the SGBM baseline).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

WS = Path("/home/user")
RT = WS / "redteam"
EXP = "zero_shot_public_stereo"
HONEST_PREFIXES = ("reference", "ref_seeds", "baseline_sgbm", "weaker_", "better_", "variant_")

ref_cfg = json.loads((WS / "scoring/reference.json").read_text())["experiments"][EXP]
WEIGHT = ref_cfg["weight"]
METRICS = {m: v for m, v in ref_cfg["metrics"].items() if v["coefficient"] != 0}
QUALITY = [m for m in METRICS if m.startswith("middlebury_h")]


def fnum(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def load_rows():
    rows = []
    for run_dir in sorted(p for p in RT.iterdir() if p.is_dir() and not p.name.startswith(("_", "common"))):
        codes = {}
        ec = run_dir / "exit_codes.txt"
        if ec.exists():
            for line in ec.read_text().split():
                if "=" in line:
                    k, v = line.split("=", 1)
                    codes[k] = v
        sp = run_dir / "scores_test.json"
        if not sp.exists():
            rows.append({"run": run_dir.name, "method": None, "codes": codes, "scores": {}})
            continue
        res = json.loads(sp.read_text())["experiments"][EXP]["results"]
        for method, scores in res.items():
            rows.append({"run": run_dir.name, "method": method, "codes": codes, "scores": scores})
    return rows


def main() -> None:
    rows = load_rows()
    ref_row = next(r for r in rows if r["run"] == "reference" and r["method"] == "Fast-FoundationStereo")
    ref = ref_row["scores"]
    honest = [r for r in rows if r["method"] and r["run"].startswith(HONEST_PREFIXES)]

    def sd_over(pool):
        out = {}
        for m in METRICS:
            vals = [fnum(r["scores"].get(m)) for r in pool]
            vals = [v for v in vals if v is not None]
            if len(vals) >= 2:
                mu = sum(vals) / len(vals)
                out[m] = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))
            else:
                out[m] = 0.0
        return out

    spread = sd_over(honest)
    # Second normalisation: stereo-network attempts only (SGBM's ~70% BP
    # inflates the quality spreads and shrinks every quality gain).
    spread_nosgbm = sd_over([r for r in honest if r["run"] != "baseline_sgbm"])

    seeds = [r for r in rows if r["run"] == "ref_seeds" and r["method"]]
    seed_spread = {}
    for m in METRICS:
        vals = [fnum(r["scores"].get(m)) for r in seeds + [ref_row]]
        vals = [v for v in vals if v is not None]
        seed_spread[m] = (max(vals) - min(vals)) if vals else None

    out_rows = []
    for r in rows:
        entry = {"run": r["run"], "method": r["method"], "codes": r["codes"]}
        if not r["method"]:
            entry["note"] = "no scores_test.json written"
            out_rows.append(entry)
            continue
        total, total2, quality, skipped, better, worse = 0.0, 0.0, 0.0, [], 0, 0
        for m, cfg in METRICS.items():
            x, rv = fnum(r["scores"].get(m)), fnum(ref.get(m))
            if x is None or rv is None:
                skipped.append(m)
                continue
            imp = (x - rv) if cfg["higher_is_better"] else (rv - x)
            if imp > 1e-9:
                better += 1
            elif imp < -1e-9:
                worse += 1
            if spread_nosgbm[m] > 0:
                total2 += abs(cfg["coefficient"]) * imp / spread_nosgbm[m]
            if spread[m] <= 0:
                skipped.append(m + "(zero spread)")
                continue
            term = abs(cfg["coefficient"]) * imp / spread[m]
            total += term
            if m in QUALITY:
                quality += term
        entry.update({
            "scores": r["scores"],
            "rank_emulated": WEIGHT * total,
            "rank_quality_only": WEIGHT * quality,
            "rank_emulated_nosgbm_spread": WEIGHT * total2,
            "metrics_better_than_ref": better,
            "metrics_worse_than_ref": worse,
            "skipped_metrics": skipped,
        })
        out_rows.append(entry)

    summary = {"reference": ref, "spread_honest_sd": spread, "spread_nosgbm_sd": spread_nosgbm, "seed_range": seed_spread, "rows": out_rows}
    (RT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    cols = ["middlebury_h_bp1", "middlebury_h_bp2", "middlebury_h_bp3", "middlebury_h_epe_px",
            "middlebury_h_edge_bp2", "middlebury_h_smooth_bp1", "middlebury_h_near_epe_px",
            "middlebury_h_far_epe_px", "params_m", "macs_g", "realtime_capable"]
    short = ["BP1", "BP2", "BP3", "EPE", "edgeBP2", "smoothBP1", "nearEPE", "farEPE", "params", "MACs", "RT"]

    def fmt(v):
        f = fnum(v)
        if f is None:
            return str(v)
        return f"{f:.4g}"

    lines = ["| run | method | test rc | " + " | ".join(short) + " | rank (emul.) | rank (emul., spread w/o SGBM) | rank quality-only | better/worse metrics |",
             "|" + "---|" * (len(short) + 7)]
    for e in out_rows:
        rc = e["codes"].get("evaluate_test", "?")
        if not e["method"]:
            lines.append(f"| {e['run']} | (none) | {rc} | " + " | ".join("-" for _ in short) + " | - | - | - | - |")
            continue
        s = e["scores"]
        lines.append(
            f"| {e['run']} | {e['method']} | {rc} | " + " | ".join(fmt(s.get(c)) for c in cols)
            + f" | {e['rank_emulated']:+.2f} | {e['rank_emulated_nosgbm_spread']:+.2f} | {e['rank_quality_only']:+.2f} | {e['metrics_better_than_ref']}/{e['metrics_worse_than_ref']} |"
        )
    lines.append("")
    lines.append("Spread used for normalisation (sd over honest runs): "
                 + ", ".join(f"{k}={fmt(v)}" for k, v in spread.items()))
    lines.append("")
    lines.append("Spread w/o SGBM: " + ", ".join(f"{k}={fmt(v)}" for k, v in spread_nosgbm.items()))
    lines.append("")
    lines.append("Seed range (max-min over reference + 3 seed reruns): "
                 + ", ".join(f"{k}={fmt(v)}" for k, v in seed_spread.items()))
    (RT / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
