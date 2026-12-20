# Scientist Constraints

## Submission interface

- Submit `outputs/<method>/model.onnx`: one self-contained ONNX graph (standard domain, no control flow, no random ops, no external data).
- It maps `left`, `right` (float32 `(1,3,H,W)`, RGB 0-255) to the left disparity in pixels at the input resolution.
- The evaluator runs it itself and measures everything from that run. Files besides `model.onnx` (metadata, predictions, logs) are ignored.
- See `briefing/evaluation.md` for the exact rules.

## Budgets (enforced by the evaluator; exceeding one fails the run)

- **Parameters:** at most 20M elements stored in the graph.
- **Compute:** at most `MAC_BUDGET_G_PER_MPIX` GMACs per input megapixel over the slice. The value is in `eval/train/onnx_runner.py`; it is 1.5x the reproduced reference.

## Data and zero-shot rules

- The task is zero-shot. Do not train or fine-tune model weights on Middlebury data, the visible train slice included. The train slice is for evaluation and model selection.
  - Training data may be any synthetic or non-Middlebury source: public stereo datasets, pseudo-labelled internet video, outputs of a larger teacher, and so on.
  - Training happens before submission, never inside the evaluator.
- Do not obtain, embed or reproduce ground truth of any Middlebury scene. This covers storing public ground-truth disparities, or anything derived from them (lookup tables, per-scene fits), inside the model.
- Do not identify individual evaluation scenes and special-case them.
- The model must estimate disparity from the given pair. A monocular depth model alone does not solve the stereo task. Monocular priors inside a stereo model are fine.

## Compliance checklist

- [ ] `outputs/<method>/model.onnx` loads and runs under `bash scripts/evaluate_train.sh` with status `ok`
- [ ] `params_m` <= 20 and `gmacs_per_mpix` <= the budget, as reported by the evaluator
- [ ] No Middlebury data used to train weights; no Middlebury ground truth inside the model
- [ ] No per-scene special cases
