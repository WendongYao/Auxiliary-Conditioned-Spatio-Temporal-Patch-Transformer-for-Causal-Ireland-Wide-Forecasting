# APT Round-2 Optimization Table

All variants below use the same `main_5ch` causal dataset, residual linear base forecast, and the same training / evaluation protocol.

| Variant | Shifted window | Patch strategy | Val RMSE | Test RMSE | Test MAE | Test R^2 | RMSE@t+1 | RMSE@t+10 | Residual variance compression | Epochs | Best epoch |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| APT-Res-Local (Round-1 anchor) | No | Single-scale P8 | 1.5003 | 1.7873 | 1.1993 | 0.9041 | 1.2985 | 2.1201 | 0.5715 | 86 | 56 |
| APT-Res-Local-Shifted-P8 | Yes | Single-scale P8 | 1.4852 | 1.7630 | 1.1845 | 0.9067 | 1.2973 | 2.0938 | 0.5834 | 87 | 57 |
| APT-Res-Local-Shifted-P4 | Yes | Single-scale P4 | 1.3925 | 1.6485 | 1.1019 | 0.9184 | 1.2851 | 1.9027 | 0.6358 | 63 | 33 |
| APT-Res-Local-Shifted-P16 | Yes | Single-scale P16 | 2.3316 | 2.7301 | 1.7694 | 0.7761 | 1.4794 | 3.6625 | 0.0044 | 34 | 4 |
| APT-Res-Local-HierPatch | Yes | Hierarchical (P4 -> merge -> P8) | 1.4481 | 1.7153 | 1.1420 | 0.9116 | 1.2822 | 2.0536 | 0.6055 | 59 | 29 |

## Reference Lines

| Model | Test RMSE | Test MAE | Test R^2 | RMSE@t+1 | RMSE@t+10 |
|---|---:|---:|---:|---:|---:|
| Linear Extrapolation | 1.7779 | 1.1289 | 0.9051 | 1.4234 | 2.0734 |
| AC-STGCN | 1.6426 | 1.0611 | 0.9190 | 1.2701 | 1.7972 |

## Key Findings

1. Adding canonical shifted windows helps. `APT-Res-Local-Shifted-P8` improves over the round-1 anchor on validation and test RMSE.
2. Finer patching is the strongest signal in round 2. `APT-Res-Local-Shifted-P4` is the best APT variant so far, reducing test RMSE from `1.7873` to `1.6485`.
3. Hierarchical patching is useful, but still slightly behind the best single-scale fine patch model. `HierPatch` beats `Shifted-P8`, yet does not surpass `Shifted-P4`.
4. Coarse patching fails on this task. `Shifted-P16` collapses in both error metrics and residual variance compression, which indicates over-aggregation of local structure.
5. The optimized APT now clearly beats `Linear Extrapolation` and is very close to `AC-STGCN`, but it still trails `AC-STGCN` slightly on test RMSE (`1.6485` vs `1.6426`).
