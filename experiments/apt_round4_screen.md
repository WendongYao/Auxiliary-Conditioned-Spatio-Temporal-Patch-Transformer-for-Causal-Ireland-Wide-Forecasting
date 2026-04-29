# APT Round-4 Screen

This round follows the hypothesis that the remaining gap is due to missing graph inductive bias at the message-passing and structural-encoding level.

Quick-screen rule:
- single seed only (`20260407`)
- only expand to 3 seeds if a candidate clearly beats the current anchor

Current anchor:
- `APT-Res-GraphBias-Adaptive-TCN-P4`

## Single-seed Results

| Variant | Message passing | Structural encoding | Diffusion graph TCN | RMSE | MAE | R^2 | RMSE@t+1 | RMSE@t+10 | Residual variance compression |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Anchor: APT-Res-GraphBias-Adaptive-TCN-P4 | No | No | No | 1.6461 | 1.0937 | 0.9186 | 1.2249 | 1.8951 | 0.6366 |
| APT-Res-GraphMP-P4 | Yes | No | No | 1.6596 | 1.1032 | 0.9173 | 1.2340 | 1.9356 | 0.6312 |
| APT-Res-GraphMP-StructEnc-P4 | Yes | Yes | No | 1.6529 | 1.0981 | 0.9179 | 1.2226 | 1.9260 | 0.6337 |
| APT-Res-DiffGraphTCN-P4 | Yes | Yes | Yes | 1.6559 | 1.1032 | 0.9176 | 1.2288 | 1.9356 | 0.6324 |

## Training Notes

| Variant | Epochs logged | Best epoch | Best val loss |
|---|---:|---:|---:|
| APT-Res-GraphMP-P4 | 50 | 20 | 0.08237 |
| APT-Res-GraphMP-StructEnc-P4 | 54 | 24 | 0.08256 |
| APT-Res-DiffGraphTCN-P4 | 51 | 21 | 0.08228 |

## Decision

1. None of the Round-4 candidates beats the current anchor on overall RMSE.
2. None of them improves `RMSE@t+10` relative to the current anchor.
3. `GraphMP + StructEnc` is the closest variant, but it still underperforms the anchor on both overall RMSE and long-horizon RMSE.
4. The current implementations of `GraphMP`, `StructEnc`, and `DiffGraphTCN` therefore do **not** justify 3-seed expansion under the agreed screening rule.

## Practical Conclusion

The current best APT remains:
- `APT-Res-GraphBias-Adaptive-TCN-P4`

What this suggests:
1. The graph-bias recipe from Round 3 was beneficial, but the current minimal message-passing upgrade is not yet stronger than the bias-only formulation.
2. The present structural encoding implementation (`degree + SPD bucket bias`) is directionally plausible but not sufficient to lower the mean error.
3. The present diffusion-graph temporal branch does not target the long-horizon gap effectively enough to justify further expansion.

## Recommended Next Step

Do not expand these Round-4 variants to 3 seeds.

If another architecture iteration is still desired, the most defensible next move is a **refinement** of the current best line rather than another broad branch:
- keep `APT-Res-GraphBias-Adaptive-TCN-P4` as the active APT model,
- focus on paper-facing analysis,
- and only revisit message passing if you are willing to redesign it more substantially rather than keep the current lightweight implementation.
