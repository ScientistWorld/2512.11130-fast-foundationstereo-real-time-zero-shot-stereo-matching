# Problem Definition

## Research Question

Stereo matching estimates a dense disparity map from a rectified left/right image pair. The goal is to produce accurate disparities on previously unseen real-world domains without per-dataset fine-tuning, while keeping the system fast and compact enough for deployment.

## Why It Matters

Accurate stereo depth is useful for robotics, autonomous driving, AR, and 3D reconstruction. Many high-quality stereo systems are too slow for real-time use, while fast systems often lose robustness under domain shift.

## Success Criteria

A successful solution should produce low bad-pixel rates on zero-shot stereo benchmarks and preserve deployment constraints: small parameter count, low machine-independent compute cost, and real-time-capable inference.
