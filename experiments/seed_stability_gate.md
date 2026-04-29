# Seed Stability Gate Check

This report compares the current best APT variant (`APT-Res-Local-Shifted-P4`) against `AC-STGCN` across three random seeds.

Assumption:
- The existing official runs with `seed=20260407` were reused as the first seed.
- Two additional official runs were added with `seed=20260417` and `seed=20260427`.

## Per-seed Test Results

| Model | Seed | RMSE | MAE | R^2 | RMSE@t+10 |
|---|---:|---:|---:|---:|---:|
| APT-Res-Local-Shifted-P4 | 20260407 | 1.6485 | 1.1019 | 0.9184 | 1.9027 |
| APT-Res-Local-Shifted-P4 | 20260417 | 1.6597 | 1.1109 | 0.9172 | 1.9142 |
| APT-Res-Local-Shifted-P4 | 20260427 | 1.6577 | 1.1021 | 0.9175 | 1.9087 |
| AC-STGCN | 20260407 | 1.6426 | 1.0611 | 0.9190 | 1.7972 |
| AC-STGCN | 20260417 | 1.5358 | 1.0204 | 0.9324 | 1.6878 |
| AC-STGCN | 20260427 | 1.6235 | 1.0563 | 0.9176 | 1.7598 |

## Aggregate Summary

| Model | RMSE mean +- std | MAE mean +- std | R^2 mean +- std | RMSE@t+10 mean +- std | Residual variance compression mean +- std |
|---|---:|---:|---:|---:|---:|
| APT-Res-Local-Shifted-P4 | 1.6553 +- 0.0060 | 1.1049 +- 0.0052 | 0.9177 +- 0.0006 | 1.9085 +- 0.0052 | 0.6330 +- 0.0024 |
| AC-STGCN | 1.6006 +- 0.0570 | 1.0459 +- 0.0246 | 0.9230 +- 0.0054 | 1.7483 +- 0.0523 | - |

## Interpretation

1. The optimized APT is highly stable across seeds. Its test RMSE standard deviation is only `0.0060`, versus `0.0570` for `AC-STGCN`.
2. Despite the tighter variance, `AC-STGCN` still has the lower mean test RMSE (`1.6006` vs `1.6553`) and the better mean `RMSE@t+10` (`1.7483` vs `1.9085`).
3. The gap in mean test RMSE is `0.0547`, which is much smaller than the original single-run gap, but it is not a statistical tie in the simple descriptive sense used here.
4. The APT residual mechanism is internally very stable: residual variance compression is `0.6330 +- 0.0024` across seeds.

## Gate Decision

Strict reading:
- The current optimized APT does **not** fully clear the gate as a decisive winner over `AC-STGCN`, because `AC-STGCN` still has the better mean RMSE and better long-horizon RMSE.

Practical reading:
- The current optimized APT **does** clear the gate as a serious paper-ready candidate for focused ablations, because it is now very close in overall RMSE, clearly stronger than simple linear extrapolation, and much more stable across seeds than the competing graph baseline.

Recommendation:
- Continue with targeted paper ablations, but keep the narrative honest: `APT-Res-Local-Shifted-P4` is competitive and stable, while `AC-STGCN` remains the strongest mean baseline under the current protocol.
