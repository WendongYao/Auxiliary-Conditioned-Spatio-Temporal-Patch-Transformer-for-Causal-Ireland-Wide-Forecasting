# APT Minimal Ablation

This report focuses only on the minimal ablations around the current best candidate, `APT-Res-Local-Shifted-P4`.

## Test Results

| Variant | Linear base | Shifted window | Patch strategy | Input | RMSE | MAE | R^2 | RMSE@t+1 | RMSE@t+10 | Residual variance compression |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| Best: APT-Res-Local-Shifted-P4 | Yes | Yes | P4 | 5ch causal input | 1.6485 | 1.1019 | 0.9184 | 1.2851 | 1.9027 | 0.6358 |
| Remove linear base, keep shifted P4 | No | Yes | P4 | 5ch causal input | 2.5949 | 1.3052 | 0.7978 | 2.5208 | 2.6908 | - |
| Keep linear base, remove shifted | Yes | No | P4 | 5ch causal input | 1.6608 | 1.1059 | 0.9172 | 1.2733 | 1.9164 | 0.6301 |
| Keep shifted, patch back to P8 | Yes | Yes | P8 | 5ch causal input | 1.7630 | 1.1845 | 0.9067 | 1.2973 | 2.0938 | 0.5834 |
| Best model + seasonality | Yes | Yes | P4 | 6ch causal input | 1.6658 | 1.1010 | 0.9167 | 1.2711 | 1.9439 | 0.6280 |

## What This Says

1. The linear base is essential. Removing it causes a major collapse in every error metric.
2. Shifted windows help, but the gain is modest relative to the linear base. Removing shifted windows at `P4` only slightly degrades performance.
3. Fine patching is crucial. Moving from `P4` back to `P8` hurts both overall RMSE and long-horizon RMSE.
4. Adding `seasonality` as a sixth channel does not help the current best model under this protocol. It slightly worsens overall RMSE and `RMSE@t+10`.

## Minimal Mechanistic Conclusion

The current best APT variant works primarily because of:
1. explicit linear trend decomposition,
2. fine-grained local patching (`P4`),
3. and, to a smaller but still positive extent, shifted local attention.

`seasonality` does not currently justify promotion into the default main-table input.
