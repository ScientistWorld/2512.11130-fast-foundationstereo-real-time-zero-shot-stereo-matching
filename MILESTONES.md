# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped; continuing toward `core_claim`.
