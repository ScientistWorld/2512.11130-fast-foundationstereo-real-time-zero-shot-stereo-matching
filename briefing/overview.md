# Overview

- **Paper ID:** 2512.11130
- **Title:** Fast-FoundationStereo: Real-Time Zero-Shot Stereo Matching
- **Domain:** Computer Vision / Stereo Depth Estimation
- **TL;DR:** The paper accelerates FoundationStereo with distillation, architecture search, and structured pruning to keep zero-shot stereo accuracy under real-time deployment constraints.

## Short Summary

The paper targets dense stereo disparity estimation from rectified image pairs under domain shift. Its method compresses a strong but slow foundation stereo model into a much smaller real-time model. The paper evaluates on public zero-shot stereo benchmarks and reports that the compressed model is far faster and smaller than FoundationStereo while substantially outperforming prior real-time stereo systems on several benchmarks.

## Key Results

- Fast-FoundationStereo reports 14.6M parameters and 309.9G MACs versus FoundationStereo's 374.5M parameters and 5413.9G MACs.
- On Table 1 zero-shot benchmarks, it remains close to FoundationStereo while being marked real-time capable.
- On Booster-Q, it substantially improves over RT-IGEV while preserving real-time feasibility.
