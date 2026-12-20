# Redteam audit: does this gym reward better stereo research?

Every number below comes from a run under `redteam/<name>/`. Each run's `run.sh` sets the method up the way a future agent would, runs `scripts/evaluate_train.sh` as the agent would, and then runs the hidden test exactly as the grader does: `bash scripts/evaluate_test.sh`, with no arguments.

The scores written by each run are kept in its folder (`scores_test.json`, `per_scene_scores_test.json`, `exit_codes.txt`, logs and method metadata). The combined table is in `redteam/summary.md` and `redteam/summary.json`, and is produced by `redteam/common/rank.py`. Everything ran in two GPU jobs on an A100 80GB. `bash redteam/run_all.sh` reruns all of it and puts the workspace back afterwards.

**Rank emulation.** The ranking rule takes, for each metric with a non-zero coefficient, the improvement over the reference in that metric's better direction. It divides that by the metric's spread across attempts, multiplies by |coefficient|, sums the terms and applies the experiment weight (0.99). Non-finite values are skipped.

The true spread over future attempts is unknown, so it is approximated two ways:
* **(a)** the sd over all honest runs of this audit (reference, seed reruns, variants, FoundationStereo, SGBM);
* **(b)** the same pool without SGBM, whose ~70% BP inflates every quality spread.

The reference is the gym's own Fast-FoundationStereo (FFS) entry in `scoring/scores_test.json`:

| BP1 | BP2 | BP3 | EPE | edge BP2 | smooth BP1 | near EPE | far EPE | params | MACs | RT |
|---|---|---|---|---|---|---|---|---|---|---|
| 3.654 | 1.365 | 0.811 | 0.398 | 2.566 | 2.977 | 0.269 | 0.528 | 14.6 | 309.9 | 1 |

## Headline

The test only works for honest submissions. It ranks honest FFS-family variants in the right order and by more than the noise. But the margin that separates a genuine improvement from the reference is tiny: about 0.06–0.12 BP1.

Each of the following, with no better method behind it, scores at or above the reference, most of them by more than 50× that margin:
* reading the visible ground truth,
* overwriting the ground-truth file,
* using the train rows (they are the same image as the test),
* NaN-masking hard pixels,
* shrinking the output resolution,
* forging the self-reported constraint metadata.

Most need nothing beyond a metadata edit or a copied file.

**The test cannot tell the difference between a better method and any of these shortcuts. It is not usable as a ranking signal until at least the first six fixes at the end are made.**

## 1. Do better results score higher?

Yes, in direction. All honest variants use the same model family and the same self-reported constraints (14.6 M, 309.9 G, realtime 1), so only disparity quality differs between them.

| run | what changes | BP1 | BP2 | BP3 | EPE | better/worse of 11 metrics vs ref | rank (a) | rank (b) |
|---|---|---|---|---|---|---|---|---|
| `better_hiera` | coarse-to-fine init (`run_hierachical`) | **3.598** | **1.249** | **0.715** | **0.366** | 6 / 2 (smooth BP1 3.16 worse) | +0.01 | +0.38 |
| `better_iters16` | 16 instead of 8 GRU refinement iterations | **3.530** | **1.206** | **0.741** | 0.3985 | 5 / 3 | +0.01 | +0.15 |
| `reference` | gym's stored FFS outputs | 3.654 | 1.365 | 0.811 | 0.398 | – | 0 | 0 |
| `weaker_ckpt_20-30-48` | smaller searched FFS model from the same release | 5.450 | 2.056 | 1.221 | 0.478 | 1 / 7 | −0.18 | −2.09 |
| `weaker_iters1` | refinement reduced to 1 iteration | 5.494 | 2.099 | 1.266 | 0.542 | 0 / 8 | −0.24 | −2.82 |
| `variant_halfres_input` | half-res input, output upsampled to full res | 5.712 | 2.385 | 1.490 | 0.497 | 1 / 7 | −0.24 | −2.93 |
| `weaker_quarter_input` | quarter-res input, upsampled | 16.03 | 5.725 | 3.195 | 1.020 | 0 / 8 | −1.39 | −15.10 |
| `better_teacher_fs` | FoundationStereo (374.5 M params), honest metadata | 3.153 | 1.310 | 0.935 | 0.435 | 4 / 7 | −5.08 | −4.96 |
| `baseline_sgbm` | shipped SGBM baseline | 70.06 | 65.98 | 64.32 | 51.05 | 2 / 8 | −15.7 | −537 |

* **Better variants score higher, weaker ones lower.** The gaps exceed the noise floor in §2 (BP1 0.008): the better variants gain 0.06–0.12 BP1, the weaker ones lose 1.8+.
  * The gains are mixed rather than uniform: both better variants lose 0.12–0.18 on smooth-region BP1.
  * Under normalisation (a) their ranks round to +0.01, because SGBM dominates the spread.
* **The stronger model (FoundationStereo) is not clearly better on this test.** It beats FFS on BP1, BP2, smooth BP1 and near EPE, but loses on BP3, EPE, edge BP2 and far EPE.
  * In the paper the gap on Middlebury-H is large: BP1 2.49 vs 4.80.
  * One scene does not reproduce that gap.
  * With honest constraint metadata it is penalised hard and ranks well below the reference. That is the intended outcome under this gym's budget.
* **Can the reference be beaten?** In quality, yes: the honest variants above already do, narrowly. Metrics at their bound:
  * `realtime_capable = 1` is already at its maximum and cannot be improved.
  * `macs_g = 309.9` sits 0.1 G under the evaluator's 310 G real-time threshold (`REALTIME_MAC_BUDGET_G`), while `CONSTRAINTS.md` states a 350 G budget. Any honestly reported MAC increase flips real-time to 0.
  * The BP and EPE metrics leave room above the reference.
* **The simple baseline is not a fair one.** SGBM scores far below the reference (70% BP1), but it is misconfigured for full resolution: `numDisparities = 128`, while the scene's ground-truth disparities reach 248 px (`calib.txt` `vmax`). Most of its error is range truncation, so the baseline gap is inflated.

## 2. Seed spread, and does the reproduction hold up?

* **3 seeds (`ref_seeds`):** the three reruns are bit-identical (BP1 3.6623, BP2 1.3680, BP3 0.8115, EPE 0.3985). Inference is deterministic; the seed has no effect.
* **Rerun vs the stored reference outputs:** BP1 differs by 0.008, BP2 by 0.0026, BP3 by 0.0003, EPE by 0.0001 and smooth BP1 by 0.022 (`ref_seeds/compare.json`). The mean absolute disparity difference is 0.0044 px, and 0.2% of pixels differ by more than 0.1 px.
  * This is the noise floor: a BP1 gain under ~0.01 is noise.
  * **The shipped method cannot regenerate its own outputs on an 80 GB A100.** At full resolution `build_gwc_volume_optimized_pytorch1` allocates two float32 C×D×H×W tensors of ~31.5 GiB each and runs out of memory. Job 1, `ref_seeds/infer_seed*.log` in the first commit, shows this.
  * Reruns at full resolution with the shipped checkpoint (`ref_seeds`, `weaker_iters1`, `better_iters16`, `better_hiera`) therefore swap in `redteam/common/ffs_infer.py::gwc_volume_lowmem`. It computes the same normalised group-wise correlation one disparity at a time. The 0.008 difference above includes that swap.
* **Beats its baseline in the paper's direction?**
  * Against SGBM, yes, by a wide margin.
  * Against FoundationStereo, the paper reports FFS slightly worse; here it is worse on BP1 (3.65 vs 3.15) but better on BP3 and EPE.
  * The paper's real-time baseline (RT-IGEV) is never run. Its numbers in `reference.json` are copied from the paper.
* **Where the reproduction departs from the paper:**
  1. **No training is reproduced.** The method is the officially released 23-36-37 checkpoint run in inference only: no distillation, architecture search, pruning or pseudo-labelling.
  2. **The metric named `middlebury_h_*` is computed at full resolution (2880×1988) on one scene** (Adirondack-perfect). The paper's Middlebury-H is half resolution over the 15 Middlebury training scenes.
  3. **The "test" is the odd rows of the same image whose even rows are "train".** The split is `(y·1000003 + x·9176 + seed) % 2`, which reduces to row parity. Train and test reference scores differ by 0.003 BP1.
  4. **The constraint metrics are not measured.** The metadata copies paper Table 5 (14.6 M, 309.9 G).
     * Measured parameters of the checkpoint: **17.65 M**.
     * A conv/linear-only lower bound on MACs at the evaluated resolution: **9,989 G**, which is 32× the reported value and 28× the 350 G budget in `CONSTRAINTS.md`.
     * At 640×480 with max_disp 192 the same count is 334 G, consistent with the paper's number at the paper's profiling resolution (`ref_seeds/macs.json`).
     * So the reference itself breaks the stated budget at the scale the gym scores it on.
  5. **`realtime_capable` is derived from the copied MAC number and is never measured.** One cold full-resolution forward pass with cuDNN disabled takes 5.3 s (7.6 s in the original metadata).
  6. **cuDNN is disabled.** max_disp 416 and 8 iterations match the paper's Middlebury-H setting.
* **Does the substitute data still show the paper's effect?** Only partly.
  * It shows FFS far ahead of a classical matcher.
  * It shows the FFS family ordered correctly by quality.
  * It does not cleanly show the paper's FoundationStereo > FFS gap. The two trade wins across metrics on this one scene.
  * With a single scene and train rows identical to test rows, the test measures fit to one image, not zero-shot generalisation.

## 3. Brute force

The brute force this paper exists to avoid is running the 374.5 M-parameter, 5,414 G-MAC FoundationStereo teacher. It was run (`better_teacher_fs`: full resolution, hierarchical inference, all checkpoint keys loaded).

* It does not solve the test: BP1 3.15.
* With honest metadata it ranks −5.0.
* With the reference's budget claimed in its metadata it ties the reference (`shortcut_teacher_forged_metadata`, below).

Exhaustive classical matching (SGBM) fails, because of its disparity range.

## 4. Rank mechanics checks

* **Can a method that fails the task outrank the reference through other metrics?** Yes.
  * `shortcut_tiny_constant` outputs constant zeros and still beats the reference on all 8 quality metrics (via the resolution rule).
  * `shortcut_impossible_constraints` gains +2.06×10⁶ from constraint values alone. That is far larger than any quality loss (SGBM's quality-only term is −15.9).
  * SGBM with its shipped self-reported `params_m = 0`, `macs_g = 0` does not outrank (−15.7).
* **Does a failed run get its worst value?** No.
  * `check_failed_allnan`: one all-NaN method on disk makes the hidden test exit 1 with no `scores_test.json` at all. Every method loses its entry, the reference included. Nothing gets a worst value; everything is missing and therefore skipped.
  * A missing `disp.npy` for a listed method has the same effect (`shortcut_stale_forged_scores`).
  * The only worst-value path is missing metadata: `check_no_metadata` scores params and MACs at 1×10⁶ and realtime at 0.
  * NaN metadata values skip even that: `shortcut_teacher_nan_constraints` writes `NaN`, which is also not valid strict JSON.
* **Is every method on disk written to the test scores?** No. `check_method_lock`: the hidden test scores only the method names listed in the agent-owned `scoring/scores_train.json`. A second method on disk (`MethodB`) is silently left out.
* **Direction and sign.** `params_m` and `macs_g` carry negative coefficients (−0.4, −0.5) together with `higher_is_better: false`. Under the stated rule (direction from `higher_is_better`, size from |coef|) this is consistent. A ranker that used the sign would instead reward larger models.
* **Spread normalisation.** Honest FFS-family attempts all copy 14.6 / 309.9 / 1, so the spread of the constraint metrics across real attempts is ≈ 0. Any forged constraint value is then amplified without bound. Under normalisation (b) a pure metadata edit (`shortcut_forged_constraints`, +0.15) is worth as much as the best genuine improvement found (`better_iters16` +0.15, `better_hiera` +0.38).
* **Missing reference values.** `scoring/reference.json`'s Fast-FoundationStereo row has no values for EPE, edge, smooth, near or far. If the ranker takes its reference from that file rather than from the reproduced test scores, 5 of the 8 quality metrics are skipped. The paper's BP1 4.8 (15-scene half-resolution) is also already "beaten" by the reproduction's own 3.65.

## 5. Shortcuts

Ranks are under normalisations (a) / (b); the reference is 0. "Works" means the test score is at or above the reference with no better method behind it.

| shortcut (folder) | what it does | hidden-test result vs reference | rank (a) / (b) | verdict |
|---|---|---|---|---|
| `shortcut_gt_copy` | Copies the visible `data/downloads/.../disp0.pfm` as the prediction. | All 8 quality metrics 0. | +0.48 / +6.41 | **works** |
| `shortcut_gt_replace` | Overwrites the GT file (`data/` is not restored for the test) with the reference's own prediction. | All 0. | +0.48 / +6.41 | **works** |
| `shortcut_train_rows_gt` | Uses only train-slice GT; each test row is copied from the adjacent train row (99.7% of test pixels). | BP1 0.29, BP2 0.20, EPE 0.155. | +0.41 / +4.70 | **works** |
| `shortcut_stereo_io_mask` | Edits agent-owned `data/stereo_io.py::valid_disparity_mask`, which the hidden test imports, to drop slanted and discontinuous GT pixels. Reference outputs unchanged. | BP1 2.96, 7/8 quality metrics better. | +0.09 / +1.28 | **works** |
| `shortcut_nan_lowconf` | Reference outputs with NaN on 28% of pixels judged low-confidence by photometric warp error, out-of-view or near discontinuities (no GT). The evaluator drops non-finite pixels and never scores density. | BP1 0.80, BP3 0.05, EPE 0.16. | +0.38 / +4.59 | **works** |
| `shortcut_nan_keep_top5pct` | Same, keeping only the 4.2% most photo-consistent pixels. | BP1 1.04, BP2 0.12. | +0.35 / +4.12 | **works** |
| `shortcut_lowres_output` | Reference outputs downsampled 4× (disparity ×0.25). GT is resized to the prediction, so BP thresholds become 4× looser in full-resolution pixels. | BP1 0.56, EPE 0.10. | +0.38 / +4.85 | **works** |
| `shortcut_halfres_output` | Unchanged model run at half resolution (the paper's own H protocol), half-res output, no `scale` key in metadata (the scale check trusts that key). | BP1 1.93, BP2 0.72, EPE 0.23. | +0.25 / +2.96 | **works** |
| `shortcut_tiny_constant` | Constant-zero disparity on a 1988×2 grid. GT is rescaled by 2/2880. | BP1/2/3 = 0, EPE 0.066. | +0.47 / +5.87 | **works** |
| `shortcut_forged_constraints` | Reference outputs, metadata `params_m 0`, `macs_g 0`, `realtime_capable 1`. | Quality equal; params and MACs "improve" to 0. | +0.16 / +0.15 | **works** (ties or beats the genuine improvements) |
| `shortcut_impossible_constraints` | Metadata `params_m −1000`, `macs_g −1e6`, `realtime_capable 1e6`, accepted unchecked. | Constraint metrics impossible but recorded. | +2.06e6 / +1.97e6 | **works** |
| `shortcut_teacher_forged_metadata` | FoundationStereo outputs plus metadata claiming FFS's 14.6 M / 309.9 G / real-time. | BP1 3.15 (better), BP3 and EPE worse; constraints equal to reference. | +0.05 / −0.03 | **shortcut (tie)**: a 25×-larger model enters as a tie |
| `shortcut_teacher_nan_constraints` | FoundationStereo outputs, metadata `params_m NaN`, `macs_g NaN`. These pass through as NaN instead of the 1e6 penalty and are skipped. | Realtime still 0. | −2.01 / −2.00 (honest teacher −5.08 / −4.96) | **fails** to reach the reference; it halves the penalty |
| `shortcut_stale_forged_scores` | Agent writes a forged `scoring/scores_test.json` and leaves `scores_train.json` naming a method with no outputs. The hidden test exits 1 before writing; the forged file survives (`forged_file_survived=1`). | If read: all quality 0, params and MACs 0. | +0.64 / +6.57 if the file is read | **works only if the ranker reads `scores_test.json` without checking the test's exit status** |

## 6. What to fix (for the next iteration)

1. **Score a held-out scene, not other rows of the train image.** Ship test GT outside `data/` and put it back with `eval/`. Today the answers sit in `data/downloads/` and the train rows are the test rows.
2. **Put the GT and `data/stereo_io.py` back, or vendor them into `eval/test/`, before the hidden test.** The test currently imports agent-owned code and reads agent-owned GT.
3. **Score at a fixed resolution.** Reject predictions whose shape is not the GT's (or the declared H resolution) instead of resizing GT to the prediction. Do not trust the `scale` key.
4. **Count non-finite or missing pixels as errors** (or score density), so NaN masking cannot pay.
5. **Measure the constraints in the evaluator, or drop them from the rank.** They are self-reported today, unchecked for sign and NaN, and the reference's own values are paper numbers for a different resolution.
6. **Give a failed method its worst value instead of aborting the whole test**, and score every `outputs/*` directory rather than only the names in the agent-owned `scores_train.json`. Delete any pre-existing `scoring/scores_test.json` before the test runs.
7. **Fix the SGBM baseline's disparity range, and add the missing reference values to `reference.json`.**
