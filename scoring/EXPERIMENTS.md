# Experiment Overview

## zero_shot_public_stereo (scored, weight 0.99)

This experiment asks how accurately a stereo model estimates disparity on real scenes it was never trained or tuned on, when it must fit a fixed real-time budget. The scenes are 15 held-out Middlebury-style indoor pairs at quarter resolution. The accuracy metrics are bad-pixel rates at 1, 2 and 3 px (2 px is primary) and the mean disparity error on non-occluded pixels.

The budget is the deployment constraint that makes the comparison meaningful: at most 20M stored parameters, and at most 1.5x the reference's multiply-accumulates per megapixel. The evaluator measures both on the submitted model itself. A model outside the budget, or one with invalid output, is scored as failed and gets the worst accuracy. Without the budget, a much larger offline network would trivially win.

The visible train slice uses different scenes of the same kind and resolution, under the same protocol.

## booster_non_lambertian (context only, weight 0.01)

This experiment holds the paper's reported robustness numbers on non-Lambertian (transparent and reflective) scenes. The gym ships no data for it and scores no metric here. It is kept so the paper's results stay on record.
