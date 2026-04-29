# Round 14A: Dynamic Precipitation Pilot

## Setting

- Objective: test whether a single dynamic exogenous driver can improve the Ireland-wide `6ch U-only` anchor without changing the backbone or forecasting protocol.
- Dynamic source: ERA5-Land hourly total precipitation, downloaded through Earth Engine and aggregated to EGMS time steps as `precip_sum`.
- Input channels: `disp`, `velocity`, `acceleration`, `day_sin`, `day_cos`, `time_mask`, `precip_sum`.
- Dataset root: `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_precip_e32n34`
- Dataset variant: `joint_7ch_dynamic_precip`
- Experiment dir: `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round14a\apt_multiscale_decoder_p4_ireland_u_6ch`
- Initialization: warm-start from the current Ireland-wide anchor checkpoint.

## Leakage Control

- The Ireland-wide chronological split is unchanged from the anchor.
- `E32N34` validation and test periods are unchanged.
- `precip_sum` is aggregated per EGMS date using only the historical interval ending at that date.
- Dynamic normalization is fit only on the training tile pool and training-period indices.
- No future precipitation values are used in feature construction.

## Training Status

- User requested that this run should stop at the current checkpoint rather than continue to natural early stopping once the trend was already clear.
- Training reached epoch `40`.
- Best checkpoint is at epoch `21`.
- Best validation loss: `0.06933113932609558`.

## Formal Evaluation From Current Best Checkpoint

### Validation

- RMSE: `1.347794`
- MAE: `0.888414`
- R²: `0.924112`
- RMSE@t+10: `1.511741`

### Test (`E32N34`)

- RMSE: `1.571340`
- MAE: `1.024718`
- R²: `0.925842`
- RMSE@t+10: `1.744191`

## Comparison Against Current Anchor

Current anchor:

- RMSE: `1.565337`
- MAE: `1.022135`
- R²: `0.926408`
- RMSE@t+10: `1.737347`

Round 14A (`6ch + precip_sum`):

- RMSE: `1.571340`
- MAE: `1.024718`
- R²: `0.925842`
- RMSE@t+10: `1.744191`

Delta (`Round14A - anchor`):

- RMSE: `+0.006003`
- MAE: `+0.002583`
- R²: `-0.000566`
- RMSE@t+10: `+0.006844`

## Conclusion

Round 14A does not beat the current Ireland-wide `6ch U-only` anchor.

The run is informative because:

- it used a clean dynamic exogenous pipeline,
- it preserved the existing causal protocol,
- and it produced a stable training trajectory with a slightly improved validation loss.

But that validation gain did not transfer to `E32N34` test performance. Both overall RMSE and long-horizon RMSE are worse than the anchor.

## Decision

- Stop Round 14 here.
- Do not continue to `Round 14B (precip_sum + API)` under the current stopping rule.
- Keep the Ireland-wide `6ch U-only` anchor as the mainline single model.
- Treat Round 14A as a negative-but-clean pilot showing that a minimal precipitation-only dynamic driver does not currently improve the forecasting result.
