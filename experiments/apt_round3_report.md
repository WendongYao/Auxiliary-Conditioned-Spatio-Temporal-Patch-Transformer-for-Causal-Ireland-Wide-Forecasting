# APT Round-3 Report

This report continues from the current anchor model `APT-Res-Local-Shifted-P4` and follows the graph-aware optimization path.

## Stage A: Graph-Aware Attention Bias (3 seeds)

| Variant | Graph prior | Mean RMSE +- std | Mean MAE +- std | Mean R^2 +- std | Mean RMSE@t+1 +- std | Mean RMSE@t+10 +- std | Mean residual variance compression |
|---|---|---:|---:|---:|---:|---:|---:|
| APT-Res-Local-Shifted-P4 | None | 1.6553 +- 0.0060 | 1.1049 +- 0.0052 | 0.9177 +- 0.0006 | 1.2895 +- 0.0068 | 1.9085 +- 0.0052 | 0.6330 |
| APT-Res-GraphBias-Static-P4 | Static 8-neighbor patch-graph bias | 1.6519 +- 0.0076 | 1.1017 +- 0.0081 | 0.9180 +- 0.0007 | 1.2970 +- 0.0156 | 1.8997 +- 0.0068 | 0.6343 |
| APT-Res-GraphBias-Adaptive-P4 | Static graph bias + adaptive adjacency correction | 1.6515 +- 0.0011 | 1.0995 +- 0.0035 | 0.9181 +- 0.0001 | 1.2910 +- 0.0022 | 1.9000 +- 0.0144 | 0.6344 |
| AC-STGCN | Graph baseline reference | 1.6006 +- 0.0570 | 1.0459 +- 0.0246 | 0.9230 +- 0.0054 | 1.2260 +- 0.0537 | 1.7483 +- 0.0523 | - |

### Stage-A Decision

1. Both graph-bias variants improve over the anchor in mean RMSE and mean `RMSE@t+10`.
2. `AdaptiveGraphBias` is the most stable model so far. Its RMSE standard deviation is only `0.0011`.
3. However, neither graph-bias variant clears the strict gate against `AC-STGCN`, because `AC-STGCN` still has the better mean RMSE and the better mean `RMSE@t+10`.

Practical conclusion:
- The graph-aware direction is valid and should be retained.
- The gap to `AC-STGCN` is no longer about gross instability; it is now about squeezing down the mean error, especially at longer horizons.

## Stage B/C: Best Graph Variant Follow-up

Follow-up was performed only on the best Stage-A branch, `APT-Res-GraphBias-Adaptive-P4`.

### Single-seed comparison (`seed=20260407`)

| Variant | RMSE | MAE | R^2 | RMSE@t+1 | RMSE@t+10 | Residual variance compression | Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| APT-Res-GraphBias-Adaptive-P4 | 1.6514 | 1.0968 | 0.9181 | 1.2885 | 1.9142 | 0.6343 | Stage-A best branch |
| APT-Res-GraphBias-Adaptive-TCN-P4 | 1.6461 | 1.0937 | 0.9186 | 1.2249 | 1.8951 | 0.6366 | Added dilated temporal convolution branch |
| APT-Res-GraphBias-Adaptive-RevIN-P4 | 1.9438 | 1.3176 | 0.8865 | 1.5906 | 2.1478 | 0.4932 | Lightweight RevIN on displacement history channel |

### TCN branch (3 seeds)

| Variant | Mean RMSE +- std | Mean MAE +- std | Mean R^2 +- std | Mean RMSE@t+1 +- std | Mean RMSE@t+10 +- std | Mean residual variance compression |
|---|---:|---:|---:|---:|---:|---:|
| APT-Res-GraphBias-Adaptive-P4 | 1.6515 +- 0.0011 | 1.0995 +- 0.0035 | 0.9181 +- 0.0001 | 1.2910 +- 0.0022 | 1.9000 +- 0.0144 | 0.6344 |
| APT-Res-GraphBias-Adaptive-TCN-P4 | 1.6482 +- 0.0031 | 1.0994 +- 0.0089 | 0.9184 +- 0.0003 | 1.2243 +- 0.0014 | 1.8919 +- 0.0071 | 0.6363 |

## What Round 3 Says

1. Graph bias is directionally correct. Both static and adaptive graph-aware models improve over the current non-graph anchor.
2. Adaptive graph bias mainly improves stability. It gives the tightest seed variance of any APT variant so far.
3. The dilated temporal branch is the best Round-3 addition. It further improves mean RMSE, mean `RMSE@t+1`, mean `RMSE@t+10`, and residual variance compression.
4. RevIN is not a good fit in the current lightweight form. It clearly degrades all key metrics and should not be pursued on this path.
5. Even after graph bias plus TCN, the mean gap to `AC-STGCN` remains. The current best APT is still competitive and much more stable than `AC-STGCN`, but not superior in mean RMSE.

## Current Best APT Candidate

Current best candidate:
- `APT-Res-GraphBias-Adaptive-TCN-P4`

Why this is the best current candidate:
1. It keeps the strongest ingredients already validated earlier: linear base, shifted local attention, and fine `P4` patching.
2. It absorbs the useful graph prior through adaptive graph-aware attention bias.
3. It adds a light temporal branch that improves both short-horizon and long-horizon error.
4. It keeps seed variance very small while improving the mean relative to the earlier anchor.

## Recommended Next Step

The most justified next move is not more patch engineering. It is:

1. keep `APT-Res-GraphBias-Adaptive-TCN-P4` as the active APT line,
2. stop the current RevIN branch,
3. and move to paper-facing focused analysis:
   - qualitative case comparison against `AC-STGCN`,
   - horizon-wise plots,
   - and a concise methods update describing graph-aware attention bias plus the temporal convolution branch.

If one more model iteration is still desired, the most defensible single next target is:
- `APT-Res-AdaptiveGraph-TCN` with a more expressive graph construction or graph-bias parameterization,
without reopening the patch-size search.
