# Fast-FoundationStereo: Real-Time Zero-Shot Stereo Matching

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2512.11130"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2512.11130-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2512.11130](https://arxiv.org/abs/2512.11130) |
|:---|:---|
| **Domain** | Computer Vision / Stereo Depth Estimation |
| **TL;DR** | The paper accelerates FoundationStereo with distillation, architecture search, and structured pruning to keep zero-shot stereo accuracy under real-time deployment constraints. |

## Summary

The paper targets dense stereo disparity estimation from rectified image pairs under domain shift. Its method compresses a strong but slow foundation stereo model into a much smaller real-time model. The paper evaluates on public zero-shot stereo benchmarks and reports that the compressed model is far faster and smaller than FoundationStereo while substantially outperforming prior real-time stereo systems on several benchmarks.

## Problem

Stereo matching estimates a dense disparity map from a rectified left/right image pair. The goal is to produce accurate disparities on previously unseen real-world domains without per-dataset fine-tuning, while keeping the system fast and compact enough for deployment.

## The paper's method

Fast-FoundationStereo compresses FoundationStereo into a real-time zero-shot stereo model while retaining much of the original model's cross-domain accuracy.

## Key results of the paper

- Fast-FoundationStereo reports 14.6M parameters and 309.9G MACs versus FoundationStereo's 374.5M parameters and 5413.9G MACs.
- On Table 1 zero-shot benchmarks, it remains close to FoundationStereo while being marked real-time capable.
- On Booster-Q, it substantially improves over RT-IGEV while preserving real-time feasibility.

## Run it

```bash
pip install sciworld
sw research 2512.11130 --mode innovate --agent claude-code
sw evaluate 2512.11130
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

