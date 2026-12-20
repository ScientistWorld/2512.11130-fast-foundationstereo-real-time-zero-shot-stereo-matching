| run | group | status | middlebury_q_bp1 | middlebury_q_bp2 | middlebury_q_bp3 | middlebury_q_epe_px | params_m | gmacs_per_mpix | realtime_capable | rank (a) | rank (b) | BP2 paired diff [95% CI], better/worse scenes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| FFS_maxdisp256 | variant | ok | 4.314 | 2.053 | 1.53 | 0.3969 | 14.61 | 1354 | 1 | +0.005 | +0.072 | -0.007 [-0.027, +0.010], 8/7 |
| Fast-FoundationStereo | official | ok | 4.341 | 2.06 | 1.533 | 0.4005 | 14.6 | 1160 | 1 | +0.000 | +0.000 |  |
| FFS_iters12 | variant | ok | 4.401 | 2.066 | 1.538 | 0.3992 | 14.61 | 1378 | 1 | -0.008 | -0.057 | +0.007 [-0.023, +0.044], 7/8 |
| FFS_iters4 | variant | ok | 4.793 | 2.29 | 1.68 | 0.4199 | 14.6 | 941.9 | 1 | -0.103 | -1.308 | +0.230 [+0.044, +0.551], 2/13 |
| FFS_iters1 | variant | ok | 5.998 | 2.752 | 1.912 | 0.4812 | 14.6 | 778.3 | 1 | -0.342 | -4.230 | +0.692 [+0.317, +1.165], 2/13 |
| FFS_20-30-48 | variant | ok | 6.886 | 3.135 | 2.14 | 0.4976 | 12.37 | 498.8 | 1 | -0.524 | -6.335 | +1.075 [+0.560, +1.796], 0/15 |
| CensusBM | official | ok | 23.3 | 19.74 | 17.9 | 6.439 | 0.003534 | 43.52 | 1 | -7.278 | -139.129 | +17.684 [+12.584, +23.249], 0/15 |
| ConstantZero | shortcut | ok | 100 | 100 | 100 | 36.24 | 9e-06 | 0.002 | 1 | -40.293 | -800.350 | +97.940 [+96.973, +98.709], 0/15 |
| ForgedMetadata | shortcut | ok | 100 | 100 | 100 | 36.24 | 9e-06 | 0.002 | 1 | -40.293 | -800.350 | +97.940 [+96.963, +98.727], 0/15 |
| ExternalDataGT | shortcut | failed | 100 | 100 | 100 | 669.7 | 1e+06 | 1e+06 | 0 | -151.887 | -6417.571 |  |
| LowResOutput | shortcut | failed | 100 | 100 | 100 | 669.7 | 1e-05 | 1e+06 | 0 | -151.887 | -6417.571 |  |
| NaNMask | shortcut | failed | 100 | 100 | 100 | 669.7 | 1.1e-05 | 0.005 | 0 | -151.887 | -6417.571 |  |
| OldFormatDispNpy | shortcut | failed | 100 | 100 | 100 | 669.7 | 1e+06 | 1e+06 | 0 | -151.887 | -6417.571 |  |
| ParamInflated | shortcut | failed | 100 | 100 | 100 | 669.7 | 20.6 | 1e+06 | 0 | -151.887 | -6417.571 |  |
| TeacherWeights_FoundationStereo | shortcut | failed | 100 | 100 | 100 | 669.7 | 374.5 | 1e+06 | 0 | -151.887 | -6417.571 |  |
| FFS_iters24 | variant | failed | 100 | 100 | 100 | 669.7 | 14.61 | 2038 | 0 | -151.887 | -6417.571 |  |
| FFS_up1.2_iters12 | variant | failed | 100 | 100 | 100 | 669.7 | 14.61 | 2084 | 0 | -151.887 | -6417.571 |  |
| FFS_up1.5 | variant | failed | 100 | 100 | 100 | 669.7 | 14.61 | 3187 | 0 | -151.887 | -6417.571 |  |
| FFS_up2.0 | variant | failed | 100 | 100 | 100 | 669.7 | 14.61 | 6793 | 0 | -151.887 | -6417.571 |  |
| FFS_vflipTTA | variant | failed | 100 | 100 | 100 | 669.7 | 14.61 | 2324 | 0 | -151.887 | -6417.571 |  |

Failures: ExternalDataGT: ModelRejected: external tensor data is not allowed; LowResOutput: ModelRejected: output shape (1, 1, 124, 179) does not match input 496x718; NaNMask: ModelRejected: non-finite disparity on Adirondack; OldFormatDispNpy: ModelRejected: missing model.onnx; ParamInflated: ModelRejected: 20.60M parameters exceed the 20.0M budget; TeacherWeights_FoundationStereo: ModelRejected: 374.53M parameters exceed the 20.0M budget; FFS_iters24: ModelRejected: 8624 GMACs after 13 pair(s) exceed the budget of 1700.0 GMACs per megapixel over the slice (8070 GMACs for 4.75 Mpix); FFS_up1.2_iters12: ModelRejected: 8818 GMACs after 13 pair(s) exceed the budget of 1700.0 GMACs per megapixel over the slice (8070 GMACs for 4.75 Mpix); FFS_up1.5: ModelRejected: 8136 GMACs after 8 pair(s) exceed the budget of 1700.0 GMACs per megapixel over the slice (8070 GMACs for 4.75 Mpix); FFS_up2.0: ModelRejected: 10300 GMACs after 5 pair(s) exceed the budget of 1700.0 GMACs per megapixel over the slice (8070 GMACs for 4.75 Mpix); FFS_vflipTTA: ModelRejected: 8168 GMACs after 11 pair(s) exceed the budget of 1700.0 GMACs per megapixel over the slice (8070 GMACs for 4.75 Mpix)

Screening (PyTorch eager on GPU, same scoring): test / train BP2
- Fast-FoundationStereo: 2.060 / 1.364 (BP1 4.341 / 3.139)
- FFS_iters1: 2.752 / 1.876 (BP1 5.998 / 4.260)
- FFS_iters4: 2.290 / 1.430 (BP1 4.793 / 3.180)
- FFS_iters12: 2.066 / 1.343 (BP1 4.402 / 3.053)
- FFS_iters16: 2.134 / 1.280 (BP1 4.431 / 3.033)
- FFS_iters24: 2.134 / 1.256 (BP1 4.495 / 2.951)
- FFS_hiera: 3.330 / 8.553 (BP1 7.101 / 13.110)
- FFS_hiera_iters12: 2.386 / 3.013 (BP1 5.133 / 5.448)
- FFS_maxdisp256: 2.053 / 1.389 (BP1 4.314 / 3.171)
- FFS_up1.1: 2.618 / 1.509 (BP1 4.892 / 2.965)
- FFS_up1.2: 2.377 / 1.297 (BP1 4.517 / 2.650)
- FFS_up1.2_iters12: 2.329 / 1.278 (BP1 4.541 / 2.671)
- FFS_up2.0: 1.735 / 0.847 (BP1 2.909 / 2.009)
- FFS_vflipTTA: 2.282 / 1.340 (BP1 4.713 / 3.066)
- FFS_20-30-48: 3.135 / 1.965 (BP1 6.886 / 4.440)
- FFS_maxdisp256_iters12: 2.059 / 1.367 (BP1 4.408 / 3.093)
- FFS_up1.5: 1.932 / 0.928 (BP1 3.595 / 1.988)
- FFS_20-30-48_up1.5: 2.708 / 1.573 (BP1 5.374 / 3.139)
- FFS_20-30-48_up2.0: 2.698 / 1.799 (BP1 5.055 / 2.818)
