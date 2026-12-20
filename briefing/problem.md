# Problem Definition

## Research Question

Stereo matching estimates a dense disparity map from a rectified left/right image pair. The goal is accurate disparity on real-world domains the model was never trained or tuned on (zero-shot generalization), from a model that is small and cheap enough to run in real time.

## Why It Matters

Accurate stereo depth is useful for robotics, autonomous driving, AR, and 3D reconstruction. The most robust stereo networks are far too large and slow for deployment, while fast networks usually lose much of their robustness when the domain changes. The interesting question is how much zero-shot accuracy a model can keep under a fixed real-time budget.

## Success Criteria

A better solution has lower disparity error (bad-pixel rates, mean error) on held-out real scenes, measured zero-shot, while staying inside the same fixed budget on stored parameters (20M) and on compute per megapixel (1.5x the reproduced real-time reference). More accuracy bought by exceeding the budget does not count. The scenes are high-resolution indoor scenes with large disparity ranges, thin structures, weak texture, reflective surfaces, and some pairs with changed exposure or lighting between the two views.
