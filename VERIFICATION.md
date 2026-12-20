# Verification Report

> Superseded by `HARDENING.md` (iteration 11): the design described here (single-scene `disp.npy` outputs, self-reported constraints, SGBM, `data/stereo_io.py`) was replaced. Kept for history.

## Initial Assessment

The workspace started at `core_claim` with a working Fast-FoundationStereo reproduction on the public Middlebury 2014 Adirondack-perfect scene. The claimed milestone is justified: the method wrapper loads the official checkpoint and runs the paper method's forward path, while evaluation reads saved disparity artifacts rather than regenerating predictions.

`python validate.py --compare` passes. The most recent validated scores are BP1 3.654%, BP2 1.365%, BP3 0.811%, EPE 0.398 px, with 14.6M parameters, 309.9G MACs, and real-time capability recorded as the deployment constraint.

## Issues Found

- Minor: `scripts/evaluate.sh` inherited the held-out evaluator's train/test default method list, which could miss a future method that only writes a new `outputs/<method>/...` tree and has not yet appeared in `scoring/scores_train.json`.
- Minor: the SGBM baseline defaulted to 0.25-scale predictions, while the reusable evaluator rejects scaled method outputs unless explicitly requested.
- Minor: generated job logs and raw trajectory files were tracked in git, and root Python cache files were left in the workspace.

## Fixes Applied

- Changed `scripts/evaluate.sh` to clear `--methods-from` so standalone public evaluation discovers method output directories by default.
- Updated `baseline/run_sgbm.py` to run at full scale by default and emit the same deployment constraint metadata fields expected by the scorer; updated `scripts/baseline.sh` to score the SGBM method key directly.
- Added `jobs/` to `.gitignore`, removed tracked generated job/trajectory artifacts from git, removed stale ignored probe downloads, and deleted root Python cache files.
- Verified that `scripts/download.sh` contains no `shared/` references and that its Middlebury and Google Drive checkpoint/config URLs resolve with HTTP 200 responses.
- Confirmed strict method separation with `python validate.py --compare`, shell syntax checks, Python bytecode compilation, and grep checks for committed `shared/` path references.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can run the reproduced method and compare against the saved scores; from-scratch agents can rely on the problem, data, and evaluation contracts without needing the paper method. The evaluation measures disparity accuracy and deployment constraints, avoids wall-clock speed as a scored metric, and passes the train/test split checks. The only evaluation command not rerun directly on the login host was `scripts/evaluate.sh`, because the host Python lacks the container dependencies; the container job already produced `scoring/scores.json`, and the validator confirms the saved artifacts and separation rules.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: high
- Key limitation: core reproduction covers one public Middlebury scene rather than the full benchmark suite.
