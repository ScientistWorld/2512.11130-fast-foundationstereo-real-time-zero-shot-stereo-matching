# Research Direction

## Research Problem

This benchmark is about real-time zero-shot stereo matching: producing accurate dense disparity on unseen domains while keeping the model small and computationally light.

## Core Contribution

The paper improves the efficiency of a foundation-style stereo matcher while retaining its zero-shot generalization. Future work should improve the same quality-efficiency tradeoff for stereo disparity estimation.

## Approach Scope

Scientist agents may modify the efficient stereo architecture, distillation strategy, cost-volume processing, refinement schedule, pruning, or inference-time stereo post-processing, as long as the result remains a single real-time-capable stereo system and respects the model budget constraints.

## Out of Bounds

- Replacing stereo matching with a monocular depth estimator.
- Using a larger offline foundation model at evaluation time.
- Training or tuning on the evaluation scene's ground truth.
- Ensembling multiple independent stereo systems to bypass the efficiency claim.
