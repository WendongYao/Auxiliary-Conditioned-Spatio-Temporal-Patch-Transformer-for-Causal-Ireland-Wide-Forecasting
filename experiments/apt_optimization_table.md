# APT Optimization Table

All variants use the same `main_5ch` causal dataset and the same training / evaluation protocol.

| Variant | Linear base | Local attention | Shifted window | Val RMSE | Test RMSE | Test MAE | Test R^2 | RMSE@t+1 | RMSE@t+10 | Residual variance compression | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| APT-Base | No | No | No | 1.7210 | 2.4253 | 1.3419 | 0.8233 | 2.3852 | 2.4864 | - | Original global APT backbone on 5ch causal input |
| APT-Res | Yes | No | No | 1.5383 | 1.8141 | 1.2207 | 0.9012 | 1.3151 | 2.1945 | 0.5589 | Deterministic linear extrapolation base forecast plus global APT residual |
| APT-Local | No | Yes | No | 1.7334 | 2.4261 | 1.3540 | 0.8232 | 2.3873 | 2.4761 | - | Local window attention only; no explicit trend decomposition |
| APT-Res-Local | Yes | Yes | No | 1.5003 | 1.7873 | 1.1993 | 0.9041 | 1.2985 | 2.1201 | 0.5715 | Linear base forecast plus local-window residual APT |

## Reference Lines

| Model | Val RMSE | Test RMSE | Test MAE | Test R^2 | RMSE@t+1 | RMSE@t+10 |
|---|---:|---:|---:|---:|---:|---:|
| Linear Extrapolation | 1.5697 | 1.7779 | 1.1289 | 0.9051 | 1.4234 | 2.0734 |
| AC-STGCN | 1.3018 | 1.6426 | 1.0611 | 0.9190 | 1.2701 | 1.7972 |

## Key Findings

1. `APT-Res` is the first clearly effective direction. Relative to `APT-Base`, test RMSE drops from `2.4253` to `1.8141`.
2. `APT-Local` alone does not help. Its test RMSE (`2.4261`) is effectively unchanged from `APT-Base`.
3. `APT-Res-Local` is the best APT variant in this round, improving over `APT-Res` and reducing test RMSE to `1.7873`.
4. Trend decomposition is the dominant win. Both residual variants also compress residual variance by more than `55%`.
5. The current local-window implementation is not yet enough to surpass the strongest references. `APT-Res-Local` remains slightly behind `Linear Extrapolation` on test RMSE and still trails `AC-STGCN`.
