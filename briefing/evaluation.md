# Evaluation

## Metrics

Disparity quality is measured with bad-pixel rates: the percentage of valid ground-truth pixels whose absolute disparity error exceeds a threshold. This environment reports Middlebury-H `BP1`, `BP2`, and `BP3`; lower is better for all three.

Deployment constraints are measured with parameter count in millions, multiply-accumulates in billions, and a binary real-time-capable indicator. Lower parameter count and MACs are better; real-time capability should be preserved.

## Baselines and Targets

The paper reports zero-shot stereo results against FoundationStereo and RT-IGEV on Middlebury, ETH3D, KITTI 2012, KITTI 2015, and Booster-Q. `scoring/reference.json` records those paper numbers. The first reproduced target in this workspace is a public Middlebury 2014 high-resolution scene with the same bad-pixel metric family.

## Evaluation Protocol

Methods write disparity predictions as `outputs/<method>/Adirondack-perfect/disp.npy` in image-pixel disparity units. `scripts/evaluate.sh` reads those predictions, loads the fixed Middlebury ground truth from `data/downloads/middlebury2014`, resizes the ground truth to the prediction resolution with disparity scaling, and writes `scoring/scores.json`. Evaluation code does not import from `method/`.
