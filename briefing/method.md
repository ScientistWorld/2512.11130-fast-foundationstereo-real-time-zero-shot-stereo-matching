# Paper's Method

## Key Contribution

Fast-FoundationStereo compresses FoundationStereo into a real-time zero-shot stereo model while retaining much of the original model's cross-domain accuracy.

## Approach

The paper keeps the FoundationStereo-style stereo pipeline but replaces expensive components with an efficient distilled network. It distills hybrid monocular and stereo priors into a single backbone, searches the cost-filtering network blockwise with per-block distillation and latency-aware selection, and applies structured pruning to the recurrent disparity refinement module. The final model is retrained with disparity and feature distillation losses from the stronger teacher.

## Main Claims

The primary claim is that the resulting model is real-time capable while remaining competitive on zero-shot stereo benchmarks. Secondary claims are that the architecture search and recurrent pruning produce large reductions in parameters and MACs with limited accuracy loss, and that the method remains robust on challenging non-Lambertian scenes.
