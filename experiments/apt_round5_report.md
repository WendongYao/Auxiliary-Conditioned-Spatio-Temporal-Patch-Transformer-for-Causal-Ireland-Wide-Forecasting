# Round 5: Decoder / Forecasting Process / Stem Optimization

## Goal

Round 5 shifts the optimization focus away from encoder-side graph priors and toward:

- multi-horizon generation process
- dense reconstruction decoder
- low-level input stem

All variants are built on the same anchor:

- `APT-Res-GraphBias-Adaptive-TCN-P4`

Unchanged components:

- linear base forecast
- shifted local attention
- adaptive graph bias
- temporal TCN branch
- patch resolution `P4`
- `main_5ch` causal input protocol

---

## Single-Seed Screen (`seed = 20260407`)

| Variant | Key change | Test RMSE | Test MAE | Test R^2 | RMSE@t+1 | RMSE@t+10 | Residual Variance Compression | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Anchor | `APT-Res-GraphBias-Adaptive-TCN-P4` | 1.6461 | 1.0893 | 0.9186 | 1.2256 | 1.8951 | 0.6366 | Reference |
| `APT-HorizonQuery-P4` | horizon query decoder | 2.7313 | 1.7378 | 0.7759 | 1.4525 | 3.6750 | -0.0005 | Stop |
| `APT-HorizonQuery-Refine-P4` | horizon query + self-refinement | 2.7309 | 1.7388 | 0.7760 | 1.4519 | 3.6744 | -0.0002 | Stop |
| `APT-MultiScaleDenseDecoder-P4` | multi-scale dense decoder | 1.5999 | 1.0561 | 0.9231 | 1.2585 | 1.7836 | 0.6567 | Expand to 3 seeds |
| `APT-ConvStem-P4` | conv stem | 1.6448 | 1.0862 | 0.9187 | 1.3181 | 1.8872 | 0.6371 | Keep as minor positive, no expansion |

### Screen Summary

- `HorizonQueryDecoder` and `HorizonQueryDecoder + SelfRefinement` failed clearly in the current implementation.
- `ConvStemP4` produced only a marginal gain over the anchor and did not justify multi-seed expansion.
- `MultiScaleDenseDecoder` was the only variant with a clear positive signal, especially on long horizon.

---

## Three-Seed Verification for `APT-MultiScaleDenseDecoder-P4`

### Per-seed Results

| Seed | Experiment directory | Test RMSE | Test MAE | Test R^2 | RMSE@t+1 | RMSE@t+10 | Residual Variance Compression |
|---|---|---:|---:|---:|---:|---:|---:|
| `20260407` | `experiments_round5_screen/seed_20260407/apt_multiscale_decoder_p4_5ch` | 1.5999 | 1.0561 | 0.9231 | 1.2585 | 1.7836 | 0.6567 |
| `20260417` | `experiments_round5_multiscale/seed_20260417/apt_multiscale_decoder_p4_5ch` | 1.6254 | 1.0780 | 0.9201 | 1.2691 | 1.8039 | 0.6457 |
| `20260427` | `experiments_round5_multiscale/seed_20260427/apt_multiscale_decoder_p4_5ch` | 1.6028 | 1.0627 | 0.9234 | 1.2621 | 1.7772 | 0.6554 |

### Aggregate Comparison

| Model | Seeds | Mean RMSE | Std RMSE | Mean MAE | Std MAE | Mean R^2 | Std R^2 | Mean RMSE@t+1 | Std RMSE@t+1 | Mean RMSE@t+10 | Std RMSE@t+10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `APT-Res-GraphBias-Adaptive-TCN-P4` | 3 | 1.6482 | 0.0025 | 1.0994 | 0.0073 | 0.9184 | 0.0002 | 1.2243 | 0.0011 | 1.8919 | 0.0058 |
| `APT-MultiScaleDenseDecoder-P4` | 3 | 1.6094 | 0.0114 | 1.0656 | 0.0089 | 0.9222 | 0.0011 | 1.2632 | 0.0043 | 1.7882 | 0.0114 |
| `AC-STGCN` | 3 | 1.6006 | 0.0465 | 1.0459 | 0.0201 | 0.9230 | 0.0044 | 1.2260 | 0.0438 | 1.7483 | 0.0427 |

---

## Training Log Summary for `APT-MultiScaleDenseDecoder-P4`

| Seed | Epochs Logged | Best Epoch | Best Val Loss |
|---|---:|---:|---:|
| `20260407` | 57 | 27 | 0.079189 |
| `20260417` | 60 | 30 | 0.079265 |
| `20260427` | 54 | 24 | 0.079748 |

---

## Main Findings

1. The decoder is a more promising breakthrough point than the encoder.
2. The current horizon-query implementation is not suitable yet for this task setting.
3. A stronger multi-scale dense decoder produces a real improvement over the previous best APT line:
   - RMSE mean improves from `1.6482` to `1.6094`
   - RMSE@t+10 mean improves from `1.8919` to `1.7882`
4. `APT-MultiScaleDenseDecoder-P4` still trails `AC-STGCN` slightly in mean RMSE and long-horizon error, but the gap is now very small.
5. `APT-MultiScaleDenseDecoder-P4` remains much more stable than `AC-STGCN` across seeds.

---

## Conclusion

Round 5 supports a clear update to the APT line:

- the new best APT variant is `APT-MultiScaleDenseDecoder-P4`

This version should replace the previous anchor in subsequent paper-facing comparisons and qualitative analysis.

Recommended next step:

- update the main result table with the new best APT line
- generate qualitative case figures and horizon-wise curves for `APT-MultiScaleDenseDecoder-P4` versus `AC-STGCN`
