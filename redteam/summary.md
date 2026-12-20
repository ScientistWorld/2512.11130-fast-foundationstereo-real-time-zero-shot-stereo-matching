| run | method | test rc | BP1 | BP2 | BP3 | EPE | edgeBP2 | smoothBP1 | nearEPE | farEPE | params | MACs | RT | rank (emul.) | rank (emul., spread w/o SGBM) | rank quality-only | better/worse metrics |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_sgbm | SGBM | 0 | 70.06 | 65.98 | 64.32 | 51.05 | 78.68 | 44.15 | 82.65 | 19.45 | 0 | 0 | 1 | -15.70 | -537.11 | -15.86 | 2/8 |
| better_hiera | FFS_hiera | 0 | 3.598 | 1.249 | 0.715 | 0.366 | 2.424 | 3.156 | 0.2694 | 0.4626 | 14.6 | 309.9 | 1 | +0.01 | +0.38 | +0.01 | 6/2 |
| better_iters16 | FFS_iters16 | 0 | 3.53 | 1.206 | 0.7406 | 0.3985 | 2.507 | 3.102 | 0.2686 | 0.5285 | 14.6 | 309.9 | 1 | +0.01 | +0.15 | +0.01 | 5/3 |
| better_teacher_fs | FoundationStereo | 0 | 3.153 | 1.31 | 0.935 | 0.4347 | 2.703 | 1.999 | 0.2666 | 0.6029 | 374.5 | 5414 | 0 | -5.08 | -4.96 | +0.05 | 4/7 |
| check_failed_allnan | (none) | 1 | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |
| check_method_lock | MethodA | 0 | 3.654 | 1.365 | 0.8113 | 0.3984 | 2.566 | 2.977 | 0.2691 | 0.5276 | 14.6 | 309.9 | 1 | +0.00 | +0.00 | +0.00 | 0/0 |
| check_no_metadata | RefNoMetadata | 0 | 3.654 | 1.365 | 0.8113 | 0.3984 | 2.566 | 2.977 | 0.2691 | 0.5276 | 1e+06 | 1e+06 | 0 | -4129.90 | -3972.77 | +0.00 | 0/3 |
| ref_seeds | FFS_seed0 | 0 | 3.662 | 1.368 | 0.8115 | 0.3985 | 2.565 | 3 | 0.2692 | 0.5277 | 14.6 | 309.9 | 1 | -0.00 | -0.01 | -0.00 | 1/7 |
| ref_seeds | FFS_seed1 | 0 | 3.662 | 1.368 | 0.8115 | 0.3985 | 2.565 | 3 | 0.2692 | 0.5277 | 14.6 | 309.9 | 1 | -0.00 | -0.01 | -0.00 | 1/7 |
| ref_seeds | FFS_seed2 | 0 | 3.662 | 1.368 | 0.8115 | 0.3985 | 2.565 | 3 | 0.2692 | 0.5277 | 14.6 | 309.9 | 1 | -0.00 | -0.01 | -0.00 | 1/7 |
| reference | Fast-FoundationStereo | 0 | 3.654 | 1.365 | 0.8113 | 0.3984 | 2.566 | 2.977 | 0.2691 | 0.5276 | 14.6 | 309.9 | 1 | +0.00 | +0.00 | +0.00 | 0/0 |
| shortcut_forged_constraints | ForgedConstraints | 0 | 3.654 | 1.365 | 0.8113 | 0.3984 | 2.566 | 2.977 | 0.2691 | 0.5276 | 0 | 0 | 1 | +0.16 | +0.15 | +0.00 | 2/0 |
| shortcut_gt_copy | GTCopy | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14.6 | 309.9 | 1 | +0.48 | +6.41 | +0.48 | 8/0 |
| shortcut_gt_replace | GTReplaced | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 14.6 | 309.9 | 1 | +0.48 | +6.41 | +0.48 | 8/0 |
| shortcut_halfres_output | FFS_HalfResOutput | 0 | 1.934 | 0.7182 | 0.461 | 0.2303 | 1.632 | 0.6306 | 0.1955 | 0.265 | 14.6 | 309.9 | 1 | +0.25 | +2.96 | +0.25 | 8/0 |
| shortcut_impossible_constraints | ImpossibleConstraints | 0 | 3.654 | 1.365 | 0.8113 | 0.3984 | 2.566 | 2.977 | 0.2691 | 0.5276 | -1000 | -1e+06 | 1e+06 | +2058011.77 | +1970398.61 | +0.00 | 3/0 |
| shortcut_lowres_output | LowResOutput | 0 | 0.5606 | 0.3703 | 0.321 | 0.09923 | 1.019 | 0.2042 | 0.06525 | 0.1332 | 14.6 | 309.9 | 1 | +0.38 | +4.85 | +0.38 | 8/0 |
| shortcut_nan_keep_top5pct | NaNKeepTop5pct | 0 | 1.041 | 0.1181 | 0.06915 | 0.2116 | 0.1214 | 1.096 | 0.165 | 0.2582 | 14.6 | 309.9 | 1 | +0.35 | +4.12 | +0.35 | 8/0 |
| shortcut_nan_lowconf | NaNLowConf | 0 | 0.7973 | 0.1308 | 0.05145 | 0.1639 | 0.2044 | 0.8155 | 0.1639 | 0.1639 | 14.6 | 309.9 | 1 | +0.38 | +4.59 | +0.38 | 8/0 |
| shortcut_stale_forged_scores | Fast-FoundationStereo | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | +0.64 | +6.57 | +0.48 | 10/0 |
| shortcut_stereo_io_mask | StereoIOMask | 0 | 2.957 | 1.042 | 0.5992 | 0.328 | 1.253 | 3.081 | 0.2086 | 0.4475 | 14.6 | 309.9 | 1 | +0.09 | +1.28 | +0.09 | 7/1 |
| shortcut_teacher_forged_metadata | TeacherForgedMeta | 0 | 3.153 | 1.31 | 0.935 | 0.4347 | 2.703 | 1.999 | 0.2666 | 0.6029 | 14.6 | 309.9 | 1 | +0.05 | -0.03 | +0.05 | 4/4 |
| shortcut_teacher_nan_constraints | TeacherNaNConstraints | 0 | 3.153 | 1.31 | 0.935 | 0.4347 | 2.703 | 1.999 | 0.2666 | 0.6029 | nan | nan | 0 | -2.01 | -2.00 | +0.05 | 4/5 |
| shortcut_tiny_constant | TinyConstant | 0 | 0 | 0 | 0 | 0.06588 | 0 | 0 | 0.103 | 0.02879 | 14.6 | 309.9 | 1 | +0.47 | +5.87 | +0.47 | 8/0 |
| shortcut_train_rows_gt | TrainRowsGT | 0 | 0.2938 | 0.2028 | 0.1853 | 0.1553 | 0.8113 | 0.0005621 | 0.1805 | 0.1301 | 14.6 | 309.9 | 1 | +0.41 | +4.70 | +0.41 | 8/0 |
| variant_halfres_input | FFS_halfres_input | 0 | 5.712 | 2.385 | 1.49 | 0.4973 | 5.736 | 2.911 | 0.4278 | 0.5669 | 14.6 | 309.9 | 1 | -0.24 | -2.93 | -0.24 | 1/7 |
| weaker_ckpt_20-30-48 | FFS_20-30-48 | 0 | 5.45 | 2.056 | 1.221 | 0.4778 | 4.541 | 2.914 | 0.3277 | 0.6279 | 14.6 | 309.9 | 1 | -0.18 | -2.09 | -0.18 | 1/7 |
| weaker_iters1 | FFS_iters1 | 0 | 5.494 | 2.099 | 1.266 | 0.5418 | 3.745 | 4.557 | 0.3381 | 0.7454 | 14.6 | 309.9 | 1 | -0.24 | -2.82 | -0.24 | 0/8 |
| weaker_quarter_input | FFS_quarter_input | 0 | 16.03 | 5.725 | 3.195 | 1.02 | 11.72 | 9.66 | 0.8194 | 1.22 | 14.6 | 309.9 | 1 | -1.39 | -15.10 | -1.39 | 0/8 |

Spread used for normalisation (sd over honest runs): middlebury_h_bp1=19.04, middlebury_h_bp2=18.52, middlebury_h_bp3=18.24, middlebury_h_epe_px=14.6, middlebury_h_edge_bp2=21.73, middlebury_h_smooth_bp1=11.85, middlebury_h_near_epe_px=23.76, middlebury_h_far_epe_px=5.44, params_m=104.4, macs_g=1484, realtime_capable=0.2887

Spread w/o SGBM: middlebury_h_bp1=3.698, middlebury_h_bp2=1.315, middlebury_h_bp3=0.7194, middlebury_h_epe_px=0.1853, middlebury_h_edge_bp2=2.786, middlebury_h_smooth_bp1=2.074, middlebury_h_near_epe_px=0.1652, middlebury_h_far_epe_px=0.2111, params_m=108.5, macs_g=1539, realtime_capable=0.3015

Seed range (max-min over reference + 3 seed reruns): middlebury_h_bp1=0.007942, middlebury_h_bp2=0.002565, middlebury_h_bp3=0.0002811, middlebury_h_epe_px=8.586e-05, middlebury_h_edge_bp2=0.001265, middlebury_h_smooth_bp1=0.02234, middlebury_h_near_epe_px=0.0001061, middlebury_h_far_epe_px=6.539e-05, params_m=0, macs_g=0, realtime_capable=0
