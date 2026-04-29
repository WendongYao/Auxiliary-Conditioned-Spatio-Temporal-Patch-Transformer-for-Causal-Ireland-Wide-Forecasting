# Final Closure Analysis Summary

## Per-sample win rate

Test sample count: `12`

- Anchor beats `AC-STGCN`: `12 / 12` (`100.0%`)
- Best prediction ensemble beats anchor: `12 / 12` (`100.0%`)

These win rates should be read as a stability check rather than a claim that every sample improves by a large margin. The pattern is that the anchor consistently dominates the strongest baseline, while the ensemble provides small but uniform corrections on top of the anchor.

## Qualitative case selection

- Anchor-success case:
  - `sample_idx = 7`
  - anchor RMSE: `1.562094`
  - `AC-STGCN` RMSE: `1.644532`
  - ensemble RMSE: `1.559503`
- Ensemble-calibration case:
  - `sample_idx = 3`
  - anchor RMSE: `1.569660`
  - `AC-STGCN` RMSE: `1.610902`
  - ensemble RMSE: `1.564104`

The first case is the cleanest qualitative example of the anchor clearly outperforming the strongest baseline. The second case is intentionally harder: the baseline is closer, and the ensemble behaves like a small calibration layer rather than a qualitatively different predictor.

## Compute / deployment cost

| Variant | Parameters | Relative inference passes | Training stages | Deployment reading |
|---|---:|---:|---:|---|
| Anchor | 13,846,676 | 1 | 1 | Best single-model mainline |
| `AC-STGCN` | 6,622,458 | 1 | 1 | Strongest graph baseline |
| Best prediction ensemble | 27,693,352 | 2 | 2 | Best number, extra inference cost |
| Best model soup | 13,846,676 | 1 | 2 | Best single-checkpoint enhancement |

This table supports the layered interpretation used in the final report: the ensemble is the strongest engineering enhancement, but it should not replace the anchor as the primary single-model claim because it doubles inference passes and requires two completed training trajectories.
