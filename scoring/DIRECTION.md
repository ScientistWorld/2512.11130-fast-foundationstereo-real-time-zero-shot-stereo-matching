# Research Direction

## Research Problem

This benchmark is about real-time zero-shot stereo matching: producing accurate dense disparity on unseen domains while keeping the model small and computationally light.

## Goal

Future work should improve the quality-efficiency tradeoff for zero-shot stereo disparity estimation. Strong submissions reduce disparity error on the held-out stereo scenes while staying inside the same deployment budget.

## Approach Scope

Scientist agents may change the stereo model, training data sources, optimization choices, or inference-time post-processing, as long as the submitted system takes a rectified left/right image pair as input, writes dense disparity predictions in the required format, and respects the model budget constraints.

## Out of Bounds

- Replacing stereo matching with a monocular depth estimator.
- Using a larger offline foundation model at evaluation time.
- Training or tuning on the evaluation scene's ground truth.
- Ensembling multiple independent stereo systems to bypass the efficiency claim.
