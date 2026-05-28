# Scientist Constraints

## Model Budget

Submissions must stay within the deployment scale of the paper's reproduced method: no more than 20M learned parameters and no more than 350G MACs for the evaluated input scale. The paper's claim is about preserving zero-shot stereo quality under a real-time budget, so larger offline stereo backbones are out of scope.

## Data

The official scored experiment uses only the provided Middlebury 2014 stereo pairs, ground-truth disparities, and non-occluded masks listed in `data/stereo_io.py`. The ground truth and non-occluded masks must not be used to tune per-scene parameters or post-processing.

## Output Contract

Submissions must write a dense disparity array to `outputs/<method>/<scene>/disp.npy` in the same pixel units and resolution as the submitted prediction image. The evaluator must remain method-agnostic and must not import code from `method/`.

## Compliance Checklist

- [ ] Model has no more than 20M parameters
- [ ] Estimated MACs are no more than 350G for the evaluated input scale
- [ ] No scene-specific tuning on any evaluated Middlebury ground truth or mask
- [ ] Predictions are written as `outputs/<method>/<scene>/disp.npy`
- [ ] Evaluation is run through `scripts/evaluate.sh`
