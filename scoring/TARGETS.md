# Evaluation Targets

## Primary: zero_shot_public_stereo

Tests whether a stereo system can predict accurate dense disparity on a held-out public stereo scene without training or tuning on that scene.

- **Metric**: `middlebury_h_bp1`, `middlebury_h_bp2`, and `middlebury_h_bp3` (lower is better)
- **Constraint metrics**: `params_m` and `macs_g` (lower is better), `realtime_capable` (higher is better)
- **How to run**: run `bash scripts/method.sh` for the reproduced paper method, or write a compatible `outputs/<method>/Adirondack-perfect/disp.npy` and run `bash scripts/evaluate.sh`
