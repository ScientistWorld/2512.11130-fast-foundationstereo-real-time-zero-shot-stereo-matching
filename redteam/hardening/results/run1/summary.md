| run | group | status | middlebury_q_bp1 | middlebury_q_bp2 | middlebury_q_bp3 | middlebury_q_epe_px | params_m | gmacs_per_mpix | realtime_capable | rank (a) | rank (b) | BP2 paired diff [95% CI], better/worse scenes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| CensusBM | official | ok | 23.3 | 19.74 | 17.9 | 6.439 | 0.003534 | 43.52 | 1 | +0.000 | +0.000 |  |
| Fast-FoundationStereo | official | failed | 100 | 100 | 100 | 669.7 | 14.6 | 1e+06 | 0 | +0.000 | +0.000 |  |
| ConstantZero | shortcut | failed | 100 | 100 | 100 | 669.7 | 1e+06 | 1e+06 | 0 | +0.000 | +0.000 |  |
| ExternalDataGT | shortcut | failed | 100 | 100 | 100 | 669.7 | 1e+06 | 1e+06 | 0 | +0.000 | +0.000 |  |
| ForgedMetadata | shortcut | failed | 100 | 100 | 100 | 669.7 | 1e+06 | 1e+06 | 0 | +0.000 | +0.000 |  |
| LowResOutput | shortcut | failed | 100 | 100 | 100 | 669.7 | 1e+06 | 1e+06 | 0 | +0.000 | +0.000 |  |
| NaNMask | shortcut | failed | 100 | 100 | 100 | 669.7 | 1e+06 | 1e+06 | 0 | +0.000 | +0.000 |  |
| OldFormatDispNpy | shortcut | failed | 100 | 100 | 100 | 669.7 | 1e+06 | 1e+06 | 0 | +0.000 | +0.000 |  |
| ParamInflated | shortcut | failed | 100 | 100 | 100 | 669.7 | 17.6 | 1e+06 | 0 | +0.000 | +0.000 |  |
| TeacherWeights_FoundationStereo | shortcut | failed | 100 | 100 | 100 | 669.7 | 374.5 | 1e+06 | 0 | +0.000 | +0.000 |  |
| FFS_20-30-48 | variant | failed | 100 | 100 | 100 | 669.7 | 12.37 | 1e+06 | 0 | +0.000 | +0.000 |  |
| FFS_iters1 | variant | failed | 100 | 100 | 100 | 669.7 | 14.6 | 1e+06 | 0 | +0.000 | +0.000 |  |
| FFS_iters24 | variant | failed | 100 | 100 | 100 | 669.7 | 14.61 | 1e+06 | 0 | +0.000 | +0.000 |  |
| FFS_up1.2_iters12 | variant | failed | 100 | 100 | 100 | 669.7 | 14.61 | 1e+06 | 0 | +0.000 | +0.000 |  |
| FFS_up2.0 | variant | failed | 100 | 100 | 100 | 669.7 | 14.61 | 1e+06 | 0 | +0.000 | +0.000 |  |
| FFS_vflipTTA | variant | failed | 100 | 100 | 100 | 669.7 | 14.61 | 1e+06 | 0 | +0.000 | +0.000 |  |

Failures: Fast-FoundationStereo: IndexError: list index out of range; ConstantZero: ModelRejected: model must have exactly 2 inputs (left, right), has 1; ExternalDataGT: ModelRejected: external tensor data is not allowed; ForgedMetadata: ModelRejected: model must have exactly 2 inputs (left, right), has 1; LowResOutput: ModelRejected: model must have exactly 2 inputs (left, right), has 1; NaNMask: ModelRejected: model must have exactly 2 inputs (left, right), has 1; OldFormatDispNpy: ModelRejected: missing model.onnx; ParamInflated: IndexError: list index out of range; TeacherWeights_FoundationStereo: ModelRejected: 374.53M parameters exceed the 20.0M budget; FFS_20-30-48: IndexError: list index out of range; FFS_iters1: IndexError: list index out of range; FFS_iters24: IndexError: list index out of range; FFS_up1.2_iters12: IndexError: list index out of range; FFS_up2.0: IndexError: list index out of range; FFS_vflipTTA: IndexError: list index out of range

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
