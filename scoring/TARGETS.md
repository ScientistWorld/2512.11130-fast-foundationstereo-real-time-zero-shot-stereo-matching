# Evaluation Targets

## Primary: zero_shot_public_stereo

Zero-shot disparity accuracy on 15 held-out Middlebury-Q pairs, measured by running the submitted ONNX model inside the evaluator under a fixed real-time budget.

- **Metrics** (lower is better, non-occluded pixels, mean over scenes): `middlebury_q_bp2` (primary, coefficient 1.0), `middlebury_q_bp1` (0.8), `middlebury_q_bp3` (0.5), `middlebury_q_epe_px` (0.4)
- **Constraint metrics** (measured by the evaluator, gates with coefficient 0): `params_m` <= 20, `gmacs_per_mpix` <= the budget (1.5x the reference), `macs_g` (context), `realtime_capable` (1 = passed every check)
- **Reference (reproduced Fast-FoundationStereo, hidden test)**: BP-1 / BP-2 / BP-3 = 4.34 / 2.06 / 1.53, EPE 0.40 px, 14.6M parameters, 1160 GMACs per megapixel (budget 1700). Train slice: 4.02 / 2.01 / 1.33, EPE 0.34
- **Baseline on the hidden test**: CensusBM BP-1 / BP-2 / BP-3 = 23.3 / 19.7 / 17.9, EPE 6.44
- **Paper (Table 1, Middlebury-Q)**: Fast-FoundationStereo BP-1/2/3 = 4.51 / 2.12 / 1.57; FoundationStereo (teacher, outside the budget) 2.64 / 1.30 / 0.96; RT-IGEV 11.28 / 5.59 / 3.77
- **How to run**: `bash scripts/method.sh` (reference), `bash scripts/baseline.sh` (baseline); any `outputs/<method>/model.onnx` is scored by `bash scripts/evaluate_train.sh` (visible) and `bash scripts/evaluate_test.sh` (hidden)

## Context only: booster_non_lambertian

Paper-reported Booster-Q numbers; no data shipped, nothing scored.
