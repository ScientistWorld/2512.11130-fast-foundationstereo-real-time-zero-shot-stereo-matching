# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-28 22:21] - method_runs
- Continuation audit reset the claimed milestone below `core_claim`.
- Tested `disp0-n.pgm` as a non-occluded mask and found the resulting public-scene scores were not plausible.
- Corrected the scorer to the standard public Middlebury2014 valid-disparity mask and added per-scene diagnostics before restoring or advancing the milestone.

### [2026-05-28 22:17] - core_claim
- The official Fast-FoundationStereo checkpoint ran end-to-end on Middlebury 2014 Adirondack-perfect at full image scale.
- Evaluation produced BP1/BP2/BP3 of 3.656/1.366/0.814 with the paper's compact-model constraint metrics recorded.
- Added Jadeplant-perfect as a second Middlebury scene for the next submitted job toward `core_claim_plus`.

## Stop Justification
- Not stopped. Next job expands the core claim to an additional public stereo setting.
