# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-28 00:00] - method_runs
- Official Fast-FoundationStereo checkpoint has executed end-to-end and produced disparity artifacts.
- Current submission will rerun the paper method at full Middlebury image scale for the core-claim check.

### [2026-05-28 00:00] - method_runs
- Audit confirmed the implementation uses the official Fast-FoundationStereo checkpoint and forward pass, not a surrogate.
- Added stale-output cleanup and a full-scale evaluation guard before resubmitting the core-claim run.

### [2026-05-28 00:00] - method_runs
- Full-scale inference started and failed inside cuDNN `grid_sample` rather than in the reproduction logic.
- Disabled cuDNN in the method wrapper to preserve the official forward computation via PyTorch's native sampling kernel.

### [2026-05-28 00:00] - core_claim
- Full-scale Fast-FoundationStereo inference completed on Middlebury 2014 Adirondack-perfect with the official checkpoint.
- Reproduced BP1 3.656%, BP2 1.366%, BP3 0.814% while preserving the paper's reported compact model constraints: 14.6M parameters, 309.9G MACs, and real-time-capable status.
- `python validate.py --compare` passes with method/evaluation separation checks.

## Stop Justification
- Stopping at `core_claim`: the paper's actual released Fast-FoundationStereo model runs end-to-end at full Middlebury scale, produces plausible zero-shot stereo accuracy, and records both quality and deployment-constraint metrics. Higher milestones would require downloading and running broader ETH3D/KITTI/Booster or multi-scene Middlebury suites.
