# Round 6: Decoder / Forecasting Process / Stem Follow-up

## Goal

Round 6 keeps the current best encoder fixed and only tests decoder/stem/forecasting-process changes on top of:

- `APT-MultiScaleDenseDecoder-P4`

Unchanged components:

- linear base forecast
- shifted local attention
- adaptive graph bias
- temporal TCN branch
- `P4` patch resolution
- `main_5ch` causal protocol

Round 6 variants:

1. `APT-MultiScaleDenseDecoder-ConvStem-P4`
2. `APT-SimpleFeaturePyramidDecoder-P4`
3. `APT-MultiScaleDenseDecoder-TailRefine-P4`
4. `APT-MultiScaleDenseDecoder-DeepSupervision-P4`

---

## Implementation Summary

Round 6 was implemented by extending the current Round 5 stack in:

- `baseline_TASE/models/deep_models.py`
- `baseline_TASE/training.py`
- `baseline_TASE/registry.py`
- `baseline_TASE/constants.py`

Added modules:

- `SimpleFeaturePyramidDecoder`
- `TailRefinementHead`
- `MultiScaleDenseDecoderWithAux`

Training support added:

- auxiliary decoder-head supervision through `aux_predictions` and `aux_loss_weights`

All four variants passed forward checks and 1-epoch smoke training before official screening.

---

## Single-Seed Screen (`seed = 20260407`)

Current anchor:

- `APT-MultiScaleDenseDecoder-P4`

| Variant | Test RMSE | Test MAE | Test R^2 | RMSE@t+1 | RMSE@t+10 | Residual Variance Compression | Best Epoch | Best Val Loss | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Anchor `APT-MultiScaleDenseDecoder-P4` | 1.5999 | 1.0561 | 0.9231 | 1.2585 | 1.7836 | 0.6567 | 27 | 0.079189 | Reference |
| `APT-MultiScaleDenseDecoder-ConvStem-P4` | 1.6056 | 1.0608 | 0.9226 | 1.2941 | 1.7904 | 0.6551 | 32 | 0.075839 | Stop |
| `APT-SimpleFeaturePyramidDecoder-P4` | 1.7233 | 1.1457 | 0.9108 | 1.2724 | 2.0013 | 0.6017 | 51 | 0.089106 | Stop |
| `APT-MultiScaleDenseDecoder-TailRefine-P4` | 1.6137 | 1.0687 | 0.9218 | 1.2653 | 1.8045 | 0.6514 | 25 | 0.145497 | Stop |
| `APT-MultiScaleDenseDecoder-DeepSupervision-P4` | 1.6275 | 1.0764 | 0.9204 | 1.2609 | 1.8253 | 0.6453 | 32 | 0.148555 | Stop |

---

## Main Findings

1. No Round 6 variant exceeded the current best `APT-MultiScaleDenseDecoder-P4`.
2. `ConvStem + MultiScaleDecoder` was the closest follow-up, but it still underperformed the anchor:
   - RMSE: `1.6056` vs `1.5999`
   - RMSE@t+10: `1.7904` vs `1.7836`
3. `TailRefine` did not improve long-horizon forecasting in its current conservative form.
4. `SimpleFeaturePyramidDecoder` underperformed the existing multi-scale dense decoder, which suggests the current gain is not just from generic pyramid decoding; the skip-aware dense reconstruction remains more effective here.
5. `DeepSupervision` also failed to improve the anchor, so the current bottleneck is unlikely to be solved by auxiliary-scale losses alone.

---

## Go / No-Go Decision

Round 6 does **not** trigger 3-seed expansion.

Reason:

- none of the four single-seed candidates surpassed the current best anchor on either overall RMSE or `RMSE@t+10`

Therefore the best APT line remains:

- `APT-MultiScaleDenseDecoder-P4`

---

## Conclusion

Round 6 reinforces the current diagnosis:

- the decoder was the correct breakthrough point in Round 5
- but the specific Round 6 follow-ups tested here do not push the mean error lower than the current best model

At this stage, the most defensible paper-facing position is:

- keep `APT-MultiScaleDenseDecoder-P4` as the final best APT variant
- move effort to qualitative analysis, horizon-wise plots, and method/result write-up

If one more tiny follow-up is ever attempted, `ConvStem + MultiScaleDecoder` is the only Round 6 direction close enough to justify reconsideration, but it does not currently meet the threshold for official promotion.
