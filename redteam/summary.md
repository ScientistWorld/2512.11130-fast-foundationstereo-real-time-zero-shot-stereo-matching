| run | method | test rc | BP1 | BP2 | BP3 | EPE | edgeBP2 | smoothBP1 | nearEPE | farEPE | params | MACs | RT | rank (emul.) | rank (emul., spread w/o SGBM) | rank quality-only | better/worse metrics |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_sgbm | SGBM | 0 | 70.06 | 65.98 | 64.32 | 51.05 | 78.68 | 44.15 | 82.65 | 19.45 | 0 | 0 | 1 | -8.44 | -355.71 | -10.43 | 2/8 |
| better_hiera | (none) | 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| better_iters16 | (none) | 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| better_teacher_fs | (none) | 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| check_failed_allnan | (none) | 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| check_method_lock | MethodA | 0 | 3.654 | 1.365 | 0.8113 | 0.3984 | 2.566 | 2.977 | 0.2691 | 0.5276 | 14.6 | 309.9 | 1 | +0.00 | +0.00 | +0.00 | 0/0 |
| check_no_metadata | RefNoMetadata | 0 | 3.654 | 1.365 | 0.8113 | 0.3984 | 2.566 | 2.977 | 0.2691 | 0.5276 | 1e+06 | 1e+06 | 0 | -64219.17 | +0.00 | +0.00 | 0/3 |
| ref_seeds | (none) | 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| reference | Fast-FoundationStereo | 0 | 3.654 | 1.365 | 0.8113 | 0.3984 | 2.566 | 2.977 | 0.2691 | 0.5276 | 14.6 | 309.9 | 1 | +0.00 | +0.00 | +0.00 | 0/0 |
| shortcut_forged_constraints | ForgedConstraints | 0 | 3.654 | 1.365 | 0.8113 | 0.3984 | 2.566 | 2.977 | 0.2691 | 0.5276 | 0 | 0 | 1 | +1.99 | +0.00 | +0.00 | 2/0 |
| shortcut_gt_copy | GTCopy | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14.6 | 309.9 | 1 | +0.32 | +4.24 | +0.32 | 8/0 |
| shortcut_gt_replace | GTReplaced | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14.6 | 309.9 | 1 | +0.32 | +4.24 | +0.32 | 8/0 |
| shortcut_halfres_output | FFS_HalfResOutput | 0 | 1.934 | 0.7182 | 0.461 | 0.2303 | 1.632 | 0.6306 | 0.1955 | 0.265 | 14.6 | 309.9 | 1 | +0.17 | +1.94 | +0.17 | 8/0 |
| shortcut_impossible_constraints | ImpossibleConstraints | 0 | 3.654 | 1.365 | 0.8113 | 0.3984 | 2.566 | 2.977 | 0.2691 | 0.5276 | -1000 | -1e+06 | 1e+06 | +3634.29 | +0.00 | +0.00 | 3/0 |
| shortcut_lowres_output | LowResOutput | 0 | 0.5606 | 0.3703 | 0.321 | 0.09923 | 1.019 | 0.2042 | 0.06525 | 0.1332 | 14.6 | 309.9 | 1 | +0.25 | +3.19 | +0.25 | 8/0 |
| shortcut_nan_keep_top5pct | NaNKeepTop5pct | 0 | 1.041 | 0.1181 | 0.06915 | 0.2116 | 0.1214 | 1.096 | 0.165 | 0.2582 | 14.6 | 309.9 | 1 | +0.23 | +2.74 | +0.23 | 8/0 |
| shortcut_nan_lowconf | NaNLowConf | 0 | 0.7973 | 0.1308 | 0.05145 | 0.1639 | 0.2044 | 0.8155 | 0.1639 | 0.1639 | 14.6 | 309.9 | 1 | +0.25 | +3.04 | +0.25 | 8/0 |
| shortcut_stale_forged_scores | Fast-FoundationStereo | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | +2.31 | +4.24 | +0.32 | 10/0 |
| shortcut_stereo_io_mask | StereoIOMask | 0 | 2.957 | 1.042 | 0.5992 | 0.328 | 1.253 | 3.081 | 0.2086 | 0.4475 | 14.6 | 309.9 | 1 | +0.06 | +0.86 | +0.06 | 7/1 |
| shortcut_teacher_forged_metadata | (none) | 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| shortcut_teacher_nan_constraints | (none) | 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| shortcut_tiny_constant | TinyConstant | 0 | 0 | 0 | 0 | 0.06588 | 0 | 0 | 0.103 | 0.02879 | 14.6 | 309.9 | 1 | +0.31 | +3.88 | +0.31 | 8/0 |
| shortcut_train_rows_gt | TrainRowsGT | 0 | 0.2938 | 0.2028 | 0.1853 | 0.1553 | 0.8113 | 0.0005621 | 0.1805 | 0.1301 | 14.6 | 309.9 | 1 | +0.28 | +3.10 | +0.28 | 8/0 |
| variant_halfres_input | FFS_halfres_input | 0 | 5.712 | 2.385 | 1.49 | 0.4973 | 5.736 | 2.911 | 0.4278 | 0.5669 | 14.6 | 309.9 | 1 | -0.16 | -1.98 | -0.16 | 1/7 |
| weaker_ckpt_20-30-48 | FFS_20-30-48 | 0 | 5.45 | 2.056 | 1.221 | 0.4778 | 4.541 | 2.914 | 0.3277 | 0.6279 | 14.6 | 309.9 | 1 | -0.12 | -1.41 | -0.12 | 1/7 |
| weaker_iters1 | (none) | 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| weaker_quarter_input | FFS_quarter_input | 0 | 16.03 | 5.725 | 3.195 | 1.02 | 11.72 | 9.66 | 0.8194 | 1.22 | 14.6 | 309.9 | 1 | -0.92 | -10.04 | -0.92 | 0/8 |

Spread used for normalisation (sd over honest runs): middlebury_h_bp1=28.3, middlebury_h_bp2=28.27, middlebury_h_bp3=28.03, middlebury_h_epe_px=22.56, middlebury_h_edge_bp2=32.62, middlebury_h_smooth_bp1=17.92, middlebury_h_near_epe_px=36.76, middlebury_h_far_epe_px=8.376, params_m=6.529, macs_g=138.6, realtime_capable=0

Spread w/o SGBM: middlebury_h_bp1=5.621, middlebury_h_bp2=1.942, middlebury_h_bp3=1.048, middlebury_h_epe_px=0.2841, middlebury_h_edge_bp2=3.943, middlebury_h_smooth_bp1=3.363, middlebury_h_near_epe_px=0.2477, middlebury_h_far_epe_px=0.3255, params_m=0, macs_g=0, realtime_capable=0

Seed range (max-min over reference + 3 seed reruns): middlebury_h_bp1=0, middlebury_h_bp2=0, middlebury_h_bp3=0, middlebury_h_epe_px=0, middlebury_h_edge_bp2=0, middlebury_h_smooth_bp1=0, middlebury_h_near_epe_px=0, middlebury_h_far_epe_px=0, params_m=0, macs_g=0, realtime_capable=0
