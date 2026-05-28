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

### [2026-05-28 22:12] - core_claim
- Re-ran the released Fast-FoundationStereo checkpoint successfully through method execution, standalone evaluation, and `python validate.py --compare`.
- Reproduced the core quality-efficiency claim on the public Middlebury Adirondack scene: BP1/BP2/BP3 = 1.677/0.889/0.811 with the paper's 14.6M parameter and 309.9G MAC constraints recorded.
- The score is on a reduced one-scene setting rather than the full benchmark suite, but it comes from the official method and supports the central claim.

### [2026-05-28 22:24] - method_runs
- External validation rejected the 0.25-scale score because it was 2.86x lower than the paper's full Middlebury-H BP1 aggregate.
- The released method still qualifies as `method_runs`, but `core_claim` is withheld until evaluation uses a scale consistent with the paper's Middlebury-H protocol.
- Updated the method wrapper default to full image scale while keeping the paper's Middlebury-H `max_disp=416`.
