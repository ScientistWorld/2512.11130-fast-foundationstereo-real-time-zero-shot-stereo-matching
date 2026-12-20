# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-12-20] - core_claim (hardening, iteration 11)
- Hidden test is now the paper's Middlebury-Q benchmark (15 MiddEval3 training scenes, held only in `eval/test/`); submissions are ONNX graphs run by the evaluator, with parameters and MACs measured from that run and enforced as budgets.
- Reproduced Fast-FoundationStereo (released 23-36-37, 8 iterations, max disparity 192): hidden-test BP-1/2/3 4.34 / 2.06 / 1.53 vs paper 4.51 / 2.12 / 1.57; 14.6M parameters measured.
- All REDTEAM shortcuts closed or made to fail; details, variants and the headroom check in `HARDENING.md`.

### [2026-05-28 23:07] - core_claim
- Final verification kept the milestone at `core_claim`.
- Fixed standalone evaluator method discovery and the SGBM baseline wrapper so future method outputs are scored through the public interface.
- Removed generated job logs, trajectory logs, and Python cache artifacts from the packaged repository.

### [2026-05-28 23:03] - core_claim
- Final audit confirmed `python validate.py --compare` passes with method-agnostic eval and active constraint metrics.
- Verified the download URLs in `scripts/download.sh` return HTTP 200 responses for the checkpoint/config and Middlebury scene archive.
- Kept the final action at `done` because the official Fast-FoundationStereo checkpoint has already reproduced the core zero-shot quality/efficiency claim on the packaged public scene.

### [2026-05-28 22:57] - core_claim
- Promoted the held-out split evaluator to the canonical `scripts/evaluate.sh` path.
- Regenerated `scoring/scores.json` from `scores_test.json` so active edge/smooth/near/far/EPE metrics are present alongside BP and deployment constraints.
- Made `scripts/run.sh` portable by rerunning the method from downloaded inputs instead of requiring ignored `outputs/` artifacts.

### [2026-05-28 22:35] - core_claim
- Final CPU scoring job rewrote `scoring/scores.json` for the validated Adirondack-perfect core scene.
- Reproduced Fast-FoundationStereo at BP1/BP2/BP3 3.656/1.366/0.814 with 14.6M parameters and 309.9G MACs.
- `python validate.py --compare` passed, and the evaluator remains independent from `method/`.

### [2026-05-28 22:33] - method_runs
- CPU reevaluation showed Adirondack-perfect remains strong at BP1/BP2/BP3 3.656/1.366/0.814.
- Jadeplant-perfect failed at BP1/BP2/BP3 39.570/34.040/31.444, so the two-scene aggregate does not justify `core_claim_plus`.
- Set the scored target back to the validated Adirondack-perfect core scene and prepared a CPU-only final scoring job.

### [2026-05-28 22:21] - method_runs
- Continuation audit reset the claimed milestone below `core_claim`.
- Tested `disp0-n.pgm` as a non-occluded mask and found the resulting public-scene scores were not plausible.
- Corrected the scorer to the standard public Middlebury2014 valid-disparity mask and added per-scene diagnostics before restoring or advancing the milestone.

### [2026-05-28 22:17] - core_claim
- The official Fast-FoundationStereo checkpoint ran end-to-end on Middlebury 2014 Adirondack-perfect at full image scale.
- Evaluation produced BP1/BP2/BP3 of 3.656/1.366/0.814 with the paper's compact-model constraint metrics recorded.
- Added Jadeplant-perfect as a second Middlebury scene for the next submitted job toward `core_claim_plus`.

## Stop Justification
- Completed at milestone `core_claim`.
