# Round 12: UK + Ireland Cross-Country Harmonized Training Pilot

## Setting

- Reference anchor: `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- Main experiment: `Ireland + UK joint training`
- Input: 6-channel `U-only` causal input
  - `disp`
  - `velocity`
  - `acceleration`
  - `day_sin`
  - `day_cos`
  - `time_mask`
- Target: future `U` only
- Validation / test target tile: `E32N34` unchanged
- Backbone / decoder / training recipe: unchanged from the Ireland-wide anchor

## Data protocol

- New processed dataset:
  - `data/processed/uk_ireland_multitile_u_joint_e32n34`
- Canonical tiles loaded: `63`
- Original Ireland reference tiles: `18`
- Added non-reference UK tiles: `45`
- Duplicate-filtering:
  - skipped parenthesized duplicate downloads: `5`
  - skipped duplicate tile source for `E32N34`: original `.zip` ignored in favor of canonical `.csv`
- Target protocol checks:
  - `E32N34` validation origins match reference Ireland-wide split
  - `E32N34` test origins match reference Ireland-wide split
  - normalization remains fit on training pool only
  - descriptors remain causal and origin-local

## Training status

- Experiment directory:
  - `experiments_multitile_round12/apt_multiscale_decoder_p4_ireland_u_6ch`
- Training was resumed across checkpoints and manually stopped for analysis after epoch `79`
- Reason for stop:
  - best validation loss stayed at epoch `34`
  - no later epoch surpassed the epoch-34 best

## Best epoch summary

- Best epoch: `34`
- Best validation loss: `0.066431`

Top validation epochs:

| Epoch | Val loss |
| ---: | ---: |
| 34 | 0.066431 |
| 40 | 0.066591 |
| 44 | 0.066616 |
| 33 | 0.066642 |
| 45 | 0.066655 |

## Best-checkpoint evaluation

Best checkpoint:

- `experiments_multitile_round12/apt_multiscale_decoder_p4_ireland_u_6ch/best_model.pth`

Validation metrics:

- RMSE: `1.356489`
- MAE: `0.893792`
- R2: `0.923129`
- RMSE@t+10: `1.539406`

Test metrics on `E32N34`:

- RMSE: `1.569631`
- MAE: `1.020994`
- R2: `0.926003`
- RMSE@t+10: `1.739833`

## Comparison to Ireland-wide anchor

Ireland-wide anchor:

- RMSE: `1.565337`
- MAE: `1.022135`
- R2: `0.926408`
- RMSE@t+10: `1.737347`

Round 12 cross-country pilot:

- RMSE: `1.569631`
- MAE: `1.020994`
- R2: `0.926003`
- RMSE@t+10: `1.739833`

Delta versus anchor:

- RMSE: `+0.004294` (worse)
- MAE: `-0.001141` (better)
- R2: `-0.000404` (worse)
- RMSE@t+10: `+0.002486` (worse)

## Conclusion

1. The Round 12 pilot is a clean negative result for the main question.
   - Expanding the harmonized training pool from Ireland-only to UK+Ireland did **not** improve the current 6ch `U-only` anchor on `E32N34`.

2. The model did train stably.
   - Validation loss improved strongly early on and reached a solid best epoch at `34`.
   - The negative result is not due to immediate instability or failed optimization.

3. The result is very close to the anchor, but not better where it matters.
   - Overall RMSE is slightly worse.
   - Long-horizon RMSE@t+10 is also slightly worse.

4. Current recommendation:
   - Do **not** proceed to `Exp-3` (`UK+Ireland joint train -> Ireland target fine-tune`) on the basis of this pilot.
   - Keep the Ireland-wide 6ch `U-only` anchor as the current mainline model.
