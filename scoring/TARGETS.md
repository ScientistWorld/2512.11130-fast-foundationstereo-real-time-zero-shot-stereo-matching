# Evaluation Targets

## Primary: zero_shot_public_stereo

Tests whether a stereo system can predict accurate dense disparity on the configured held-out public Middlebury scene without training or tuning on that scene.

- **Metric**: `middlebury_h_bp1`, `middlebury_h_bp2`, and `middlebury_h_bp3` on finite positive-disparity Middlebury public-scene pixels (lower is better)
- **Constraint metrics**: `params_m` and `macs_g` (lower is better), `realtime_capable` (higher is better)
- **How to run**: run `bash scripts/method.sh` for the reproduced paper method, or write compatible `outputs/<method>/<scene>/disp.npy` files for the Middlebury scenes and run `bash scripts/evaluate.sh`
