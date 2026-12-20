# Train/Test Evaluation Design Notes

> Superseded by `HARDENING.md` (iteration 11): the design described here (single-scene `disp.npy` outputs, self-reported constraints, SGBM, `data/stereo_io.py`) was replaced. Kept for history.

## Checks Performed

- Reviewed `eval/train/evaluate.py`, `eval/test/evaluate.py`, `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and `scoring/reference.json`.
- Confirmed the wrapper scripts point at their respective slice directories and pass `bash -n`.
- Grepped for train/test cross-imports and copy-paste path leaks. The test evaluator still reads `scoring/scores_train.json` only to discover method names, which is intentional so final scoring follows the method set developed on the visible slice.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.

## Changes Made

- Fixed a partial-output shortcut: both train and test now require every requested scene prediction under `outputs/<method>/<scene>/disp.npy` instead of silently averaging whichever scenes exist.
- Added metric triangulation to both slices:
  - overall BP-1/BP-2/BP-3 remain the headline Middlebury-H accuracy metrics,
  - EPE catches large-error magnitude that threshold-only scoring can hide,
  - edge BP-2 stresses disparity discontinuities,
  - smooth-region BP-1 catches noisy predictions in low-gradient areas,
  - near/far EPE splits disparity ranges so a method cannot optimize only one depth band.
- Updated `scoring/reference.json` so the active ranking schema matches the metrics emitted by `eval/train/` and `eval/test/`.
- Kept unimplemented Middlebury-Q, ETH3D, KITTI, and Booster metrics as zero-coefficient context entries in `reference.json` so paper-reported results validate without affecting active train/test ranking.
- Set the unimplemented Booster-Q experiment to a minimal structural weight with zero coefficients. Its paper numbers remain context, but it does not affect the score because this workspace does not ship Booster data or a Booster evaluator.
- Added the required `higher_is_better`, `coefficient`, and `description` fields to active metrics.
- Fixed a validation failure where paper-reported context result keys were not present in the `metrics` registry and a zero experiment weight was rejected by `validate.py`.

## Runtime Concerns For Next Iteration

- The train/test split is still a deterministic pixel split over two Middlebury scenes, not a fully independent dataset split. This is much stronger than a single-scene/single-metric scorer, but a future runner should watch for train/test gaps that are too small to expose scene-level overfitting.
- The new strata use ground-truth disparity gradient and disparity percentiles after resizing ground truth to the prediction shape. This keeps preprocessing consistent with the existing evaluator, but it should be checked numerically during the runner iteration for empty or near-empty strata on unusual prediction resolutions.
- Constraint metrics depend on method metadata. Missing metadata receives a large penalty for `params_m` and `macs_g` and `0` for `realtime_capable`; future methods need to emit compatible `metadata.json` files.
- I did not run the evaluators or generate scores, per the designer-iteration restriction.
- `python validate.py` passed after the validation-specific `reference.json` repair.
