# Progress

## What Works

- Paper analysis is complete enough to define the core reproduction target.
- The official Fast-FoundationStereo repository is cloned under `method/`.
- The official `23-36-37` checkpoint and config are downloaded under `data/downloads/ffs_weights/`.
- The Middlebury 2014 Adirondack-perfect core scene and Jadeplant-perfect diagnostic scene are downloaded under `data/downloads/middlebury2014/`.
- A headless method wrapper writes raw disparity predictions to `outputs/Fast-FoundationStereo/Adirondack-perfect/disp.npy`.
- The method wrapper can run a comma-separated Middlebury scene list and writes outputs to `outputs/Fast-FoundationStereo/<scene>/`.
- Evaluation is method-agnostic and reads prediction artifacts rather than rerunning the method.
- Evaluation now averages available Middlebury scene prediction artifacts from `outputs/<method>/<scene>/disp.npy` using finite positive public-scene Middlebury PFM disparities, with per-scene diagnostics written separately.
- Local audit checks pass: shell syntax, Python bytecode compilation, and `python validate.py`.
- The released method completed one GPU inference run on Middlebury Adirondack with the official checkpoint and wrote prediction artifacts.
- The reproduced path completes in the container: method inference, evaluation, `scoring/scores.json`, and `python validate.py --compare`.
- The previous 0.25-scale run is not accepted as a core-claim score because its BP1 value is too far from the paper's full Middlebury-H aggregate.

## Results

Current audited milestone is `method_runs` pending a CPU-only rewrite of `scoring/scores.json` for the validated Adirondack-perfect core scene. The full-scale official Fast-FoundationStereo checkpoint completed on Middlebury 2014 `Adirondack-perfect`:

- Experiment: `zero_shot_public_stereo`
- Scene: Middlebury 2014 `Adirondack-perfect` at full image scale (`scale=1.0`)
- Fast-FoundationStereo: BP1 3.656%, BP2 1.366%, BP3 0.814%
- Paper aggregate for Fast-FoundationStereo on Middlebury-H: BP1 4.80%, BP2 2.20%, BP3 1.60%
- Constraint metrics recorded with the score: 14.6M parameters, 309.9G MACs, `realtime_capable=1`

A previous 0.25-scale run produced valid artifacts but was rejected by external validation because the easier scale gave overly optimistic bad-pixel rates:

- Experiment: `zero_shot_public_stereo`
- Scene: Middlebury 2014 `Adirondack-perfect` at 0.25 scale, now superseded
- Superseded Fast-FoundationStereo: BP1 1.677%, BP2 0.889%, BP3 0.811%
- Paper aggregate for Fast-FoundationStereo on Middlebury-H: BP1 4.80%, BP2 2.20%, BP3 1.60%
- Constraint metrics recorded with the score: 14.6M parameters, 309.9G MACs, `realtime_capable=1`

A two-scene expansion on Adirondack-perfect and Jadeplant-perfect did not support `core_claim_plus`:

- Two-scene average: BP1 21.613%, BP2 17.703%, BP3 16.129%
- Adirondack-perfect diagnostic: BP1 3.656%, BP2 1.366%, BP3 0.814%
- Jadeplant-perfect diagnostic: BP1 39.570%, BP2 34.040%, BP3 31.444%

The accepted core result therefore remains the Adirondack-perfect run using the same official checkpoint at full image scale with `max_disp=416`.

## Remaining

- The next submitted job reevaluates the existing official-method Adirondack-perfect output and writes the final core-claim `scoring/scores.json`.
- Higher milestones would require diagnosing the Jadeplant-perfect failure or adding ETH3D/KITTI subsets from the paper's full benchmark matrix.
- A CPU SGBM baseline is implemented for evaluator sanity checks but was not needed for the core-claim score.

## Issues

- The official demo script is interactive and does not save raw disparity, so this workspace uses a headless wrapper around the same model forward pass.
- Full Middlebury/ETH3D/KITTI/Booster benchmark reproduction is larger than the first smoke test and is deferred until the core method run is verified.
- The CUDA base image may not provide `uv`; `environment/setup.sh` now bootstraps it during the setup phase if needed.
- The first setup attempt failed because the setup phase could not see the workspace-relative official `requirements.txt`; `environment/setup.sh` now installs the required Python packages explicitly.
- The first GPU job failed during model import because Triton initialized a compiler-dependent CUDA helper even though the reproduction uses the official PyTorch cost-volume path. `FFS_DISABLE_TRITON=1` now disables that unused backend.
- The second GPU job completed method inference but failed in evaluation because executing `eval/evaluate_stereo.py` by path hid the workspace root from `sys.path`. The evaluator now inserts the root explicitly and uses NumPy-only nearest-neighbor resizing.
- The 0.25-scale job's reproduced Middlebury scene score was better than the paper's Middlebury-H aggregate by too much for automated validation. The core run now uses full image scale instead of scale-reduced evaluation.
- Audit found stale 0.25-scale outputs could still be evaluated. `scripts/run.sh` now removes stale prediction and score artifacts before running the method, and the evaluator rejects scale-reduced Fast-FoundationStereo metadata unless `--allow-scaled` is explicitly passed.
- The full-scale job reached the official model forward pass but failed in cuDNN `grid_sample` with a non-contiguous correlation volume. The wrapper now disables cuDNN so PyTorch uses the native sampler for the same computation.
- Continuation audit tested `disp0-n.pgm` as a non-occluded mask, but that produced implausibly bad public-scene scores. Public Middlebury2014 loaders use finite positive PFM disparities as the valid mask for these downloadable train scenes, so the evaluator has been corrected to that protocol and now writes per-scene diagnostics.

## Deviations from Paper

- The first accepted experiment evaluates public Middlebury 2014 training scenes rather than the full hidden MiddEval3 benchmark suite. The public scenes provide PFM ground truth but not the hidden benchmark non-occlusion masks, so the reusable scorer follows the standard public-scene valid-disparity mask. The method run keeps the paper's actual inference algorithm, full image scale, and `max_disp=416`.
- Wall-clock runtime is not used as a scored metric because the evaluation hardware may vary. The scoring contract uses parameter count, MACs, and real-time capability as the deployment constraints.
- `TORCH_COMPILE_DISABLE=1` is set for the smoke run to reduce setup/runtime fragility. This bypasses PyTorch graph compilation but preserves the same model forward computation.
- The Triton cost-volume backend is disabled for this reproduction because `method/run_fast_foundationstereo.py` explicitly calls the official `optimize_build_volume="pytorch1"` path.
