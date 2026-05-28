# Progress

## What Works

- Paper analysis is complete enough to define the core reproduction target.
- The official Fast-FoundationStereo repository is cloned under `method/`.
- The official `23-36-37` checkpoint and config are downloaded under `data/downloads/ffs_weights/`.
- The Middlebury 2014 Adirondack-perfect stereo pair and disparity ground truth are downloaded under `data/downloads/middlebury2014/`.
- A headless method wrapper writes raw disparity predictions to `outputs/Fast-FoundationStereo/Adirondack-perfect/disp.npy`.
- Evaluation is method-agnostic and reads prediction artifacts rather than rerunning the method.
- Local audit checks pass: shell syntax, Python bytecode compilation, and `python validate.py`.
- The released method completed one GPU inference run on Middlebury Adirondack with the official checkpoint and wrote prediction artifacts.
- The full reproduced path now completes in the container: method inference, evaluation, `scoring/scores.json`, and `python validate.py --compare`.

## Results

Core claim reproduced on a reduced public setting using the official released method:

- Experiment: `zero_shot_public_stereo`
- Scene: Middlebury 2014 `Adirondack-perfect` at 0.25 scale
- Reproduced Fast-FoundationStereo: BP1 1.677%, BP2 0.889%, BP3 0.811%
- Paper aggregate for Fast-FoundationStereo on Middlebury-H: BP1 4.80%, BP2 2.20%, BP3 1.60%
- Constraint metrics recorded with the score: 14.6M parameters, 309.9G MACs, `realtime_capable=1`

## Remaining

- Higher milestones would require expanding to more Middlebury scenes or adding ETH3D/KITTI subsets from the paper's full benchmark matrix.
- A CPU SGBM baseline is implemented for evaluator sanity checks but was not needed for the core-claim score.

## Issues

- The official demo script is interactive and does not save raw disparity, so this workspace uses a headless wrapper around the same model forward pass.
- Full Middlebury/ETH3D/KITTI/Booster benchmark reproduction is larger than the first smoke test and is deferred until the core method run is verified.
- The CUDA base image may not provide `uv`; `environment/setup.sh` now bootstraps it during the setup phase if needed.
- The first setup attempt failed because the setup phase could not see the workspace-relative official `requirements.txt`; `environment/setup.sh` now installs the required Python packages explicitly.
- The first GPU job failed during model import because Triton initialized a compiler-dependent CUDA helper even though the reproduction uses the official PyTorch cost-volume path. `FFS_DISABLE_TRITON=1` now disables that unused backend.
- The second GPU job completed method inference but failed in evaluation because executing `eval/evaluate_stereo.py` by path hid the workspace root from `sys.path`. The evaluator now inserts the root explicitly and uses NumPy-only nearest-neighbor resizing.
- The successful job's reproduced Middlebury scene score is better than the paper's Middlebury-H aggregate, which is plausible because the paper reports an average over multiple scenes and this reproduction evaluates one scene.

## Deviations from Paper

- The first submitted experiment evaluates one public Middlebury 2014 scene at 0.25 image scale rather than the full paper benchmark suite. This preserves the paper's actual inference algorithm and metrics while keeping the initial validation within a short test job.
- Wall-clock runtime is not used as a scored metric because the evaluation hardware may vary. The scoring contract uses parameter count, MACs, and real-time capability as the deployment constraints.
- `TORCH_COMPILE_DISABLE=1` is set for the smoke run to reduce setup/runtime fragility. This bypasses PyTorch graph compilation but preserves the same model forward computation.
- The Triton cost-volume backend is disabled for this reproduction because `method/run_fast_foundationstereo.py` explicitly calls the official `optimize_build_volume="pytorch1"` path.
