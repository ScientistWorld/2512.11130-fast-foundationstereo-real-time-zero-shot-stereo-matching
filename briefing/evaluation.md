# Evaluation

## What a submission is

A submission is one file, `outputs/<method>/model.onnx`: an ONNX graph that maps a rectified stereo pair to the left-view disparity. The evaluator runs the graph itself, with ONNX Runtime on the CPU (graph optimizations off, one thread). It scores the tensor that run returns. It never reads numbers, flags or predictions that a method writes about itself.

- **Inputs:** exactly two graph inputs, left image then right image. Each is float32 with shape `(1, 3, H, W)`, RGB, raw 0-255 values.
  - `H` and `W` should be symbolic, because test images come in many sizes (about 280 to 500 rows and 350 to 750 columns).
  - A fixed size is accepted if it is at least as large as every image. The evaluator then edge-pads the image at the bottom and right and crops the output back. The padding counts toward the compute budget.
- **Output:** the first graph output is the disparity in pixels at the input resolution, with shape `(1, 1, H, W)`, `(1, H, W)` or `(H, W)`.
- **Format rules:**
  - The file is self-contained: no external tensor data.
  - Only the standard ONNX operator domain is allowed.
  - No control flow (`If`, `Loop`, `Scan`), no random ops, no model-local functions.
  - A few ops whose cost the counter cannot model are rejected (e.g. `Attention`, `DFT`, `STFT`, `Det`, `RoiAlign`, `NonMaxSuppression`, string ops). Build them from MatMul, Conv and elementwise ops instead.

## Budgets (constraints, checked by the evaluator)

- **Parameters:** every element stored in the graph (initializers and `Constant` nodes) is counted. At most 20M (`params_m`).
- **Compute:** the evaluator counts multiply-accumulates of every executed node from ONNX Runtime's per-node profile of its own run, using the real input and output shapes.
  - Conv, ConvTranspose, MatMul, Gemm, Einsum and RNNs are counted exactly.
  - Elementwise ops, reductions, normalizations, gathers and resizes cost one operation per element.
  - Pure data movement is free.
- **Compute budget:** total MACs over a slice divided by its total input megapixels (`gmacs_per_mpix`) must not exceed the budget in `eval/train/onnx_runner.py` (`MAC_BUDGET_G_PER_MPIX`). The budget is fixed at 1.5x the reproduced real-time reference, rounded up to 50 G. `macs_g` reports the mean MACs per pair.
- **Failure:** a run fails if it breaks a format rule, exceeds a budget, returns a wrong-shaped or non-finite disparity, or is missing. A failed run gets the worst value of every quality metric: BP = 100 and EPE = the image width, its maximum after clipping. It also gets `realtime_capable = 0`.

## Metrics (lower is better)

Per scene, on pixels with ground truth that are not occluded in the right view, after clipping predictions to `[0, image width]`:

- `middlebury_q_bp2` (primary): percentage of pixels with absolute disparity error above 2 px.
- `middlebury_q_bp1`, `middlebury_q_bp3`: the same with 1 px and 3 px thresholds.
- `middlebury_q_epe_px`: mean absolute disparity error in pixels.

Each metric is averaged over the scenes with equal weight per scene.

## Slices

- **Train (visible):** 15 pairs from 12 Middlebury 2014 scenes at quarter resolution, including 3 pairs with an exposure- or lighting-changed right image. The quarter-resolution ground truth and masks are built the way the benchmark builds its own (median of each 4x4 block).
  - Built by `data/prepare_middlebury_train.py` from the public full-resolution scenes that `scripts/download.sh` fetches.
  - `bash scripts/evaluate_train.sh` (or `scripts/evaluate.sh`) scores every `outputs/*/model.onnx` and writes `scoring/scores_train.json` (or `scores.json`). It writes per-scene details next to it.
  - Use this slice for development and model selection. Do not use it as training data for model weights: the task is zero-shot.
- **Test (hidden):** 15 held-out real stereo pairs of the same kind and resolution, from different scenes, with the same protocol and budgets.
  - Their images and ground truth exist only inside the hidden evaluator, which reads the ground truth only after the model has returned.
  - `bash scripts/evaluate_test.sh` (no arguments) scores every method directory under `outputs/` and writes `scoring/scores_test.json`. Only that file is ranked.

## Baselines

- `Fast-FoundationStereo`: the reproduced real-time reference, packaged as ONNX by `bash scripts/method.sh`.
- `CensusBM`: a classical census-transform block matcher, also an ONNX graph, packaged by `bash scripts/baseline.sh`.
- `scoring/reference.json` also keeps paper-reported numbers for other benchmarks and methods as context (coefficient 0).
