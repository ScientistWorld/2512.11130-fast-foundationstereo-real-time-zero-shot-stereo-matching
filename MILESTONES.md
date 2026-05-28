# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-05-28 21:29] - none
- Read the paper and identified the core claim: real-time zero-shot stereo matching with substantially lower compute than FoundationStereo.
- Cloned the official Fast-FoundationStereo implementation and downloaded the released checkpoint used for the main paper setting.
- Added a method wrapper, Middlebury data loader, method-agnostic evaluator, reference metrics, environment scripts, and a first GPU job script.

### [2026-05-28 21:33] - none
- Audited the inherited workspace before claiming any milestone.
- Confirmed validation passes locally, required downloads are present, and no prior job outputs exist.
- Fixed a setup portability risk by bootstrapping `uv` when the CUDA base image does not provide it.

### [2026-05-28 21:44] - none
- Environment setup failed before job submission because setup ran without `/home/user/method/Fast-FoundationStereo/requirements.txt` available.
- Replaced the workspace-relative requirements reference with an explicit package list in `environment/setup.sh`.
- Disabled PyTorch compile in the smoke-run shell script to avoid JIT/compiler overhead on the first validation job.

### [2026-05-28 21:56] - none
- First GPU job reached model loading but failed because the unused Triton backend tried to compile a helper library and no C compiler was available in the runtime image.
- Disabled the Triton backend for the PyTorch cost-volume reproduction path used by this workspace.

### [2026-05-28 22:05] - method_runs
- The released Fast-FoundationStereo checkpoint completed inference on the Middlebury Adirondack stereo pair and wrote raw disparity artifacts.
- The job failed afterward in standalone evaluation because Python could not import the sibling `data/` package when executing `eval/evaluate_stereo.py` by path.
- Patched the evaluator entrypoint to add the workspace root to `sys.path` and removed an unnecessary OpenCV dependency from the scorer.
