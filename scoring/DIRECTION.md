# Research Direction

## Research Problem

Real-time zero-shot stereo matching: produce accurate dense disparity on unseen real domains with a model that fits a fixed real-time budget.

## Goal

Lower the held-out bad-pixel rates (BP-2 first) and mean disparity error, compared with the reproduced reference, while staying within 20M stored parameters and 1.5x the reference's MACs per megapixel. Gains must come from a better model, better training, or better use of the same compute. Exceeding the budget scores as a failure, not as a gain.

## Approach Scope

Anything that ends in a single ONNX stereo graph within the budgets is in scope. Examples:

- the network architecture and its components (features, cost volume, aggregation, refinement);
- training data (synthetic or non-Middlebury real, pseudo-labels);
- distillation from larger models during training;
- quantization or pruning;
- inference-time procedures inside the graph (multi-scale, iterative refinement, test-time augmentation), as long as their compute is within the budget.

## Out of Bounds

- Training or fine-tuning weights on Middlebury data (including the visible train slice) or on any evaluation scene.
- Embedding ground truth or anything derived from it in the model, or special-casing individual scenes.
- Running a larger model whose parameters or compute exceed the budgets, whatever the packaging.
- Replacing stereo matching with monocular depth alone.
