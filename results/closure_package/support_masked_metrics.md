# Support-Masked Sensitivity Check

This report recomputes test metrics on the same saved predictions used by the archived experiments,
but only over target cells with positive rasterized observation support (`time_mask > 0` in the
reconstructed future support maps). Full-grid metrics are shown alongside support-masked metrics.

| Model | Support ratio | Full RMSE | Masked RMSE | Full MAE | Masked MAE | Full R2 | Masked R2 | Full RMSE@t+10 | Masked RMSE@t+10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| APT ensemble | 80.93% | 1.561904 | 1.735776 | 1.018946 | 1.249708 | 0.926730 | 0.922680 | 1.726965 | 1.919101 |
| APT anchor | 80.93% | 1.565337 | 1.739561 | 1.022135 | 1.253153 | 0.926408 | 0.922343 | 1.737347 | 1.930583 |
| No time_mask | 80.93% | 1.575769 | 1.751097 | 1.029127 | 1.261470 | 0.925423 | 0.921309 | 1.747498 | 1.941643 |
| No tile embedding | 80.93% | 1.584504 | 1.760945 | 1.032252 | 1.267347 | 0.924594 | 0.920422 | 1.764853 | 1.961225 |
| Single-tile best APT | 80.93% | 1.599911 | 1.777692 | 1.056098 | 1.288935 | 0.923121 | 0.918901 | 1.783637 | 1.981702 |
| AC-STGCN | 80.93% | 1.618560 | 1.796850 | 1.076892 | 1.295954 | 0.921318 | 0.917144 | 1.845327 | 2.048249 |

## Reading

- `support_ratio` is the fraction of target cells retained by the reconstructed support mask.
- `unsupported_ratio = 1 - support_ratio` are cells that enter the released benchmark only through zero fill.
- The masked metrics use the exact same saved `pred_test.npy` files; only the evaluation mask changes.
