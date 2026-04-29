# Round 13A: Static Terrain Minimal Enhancement

## Setup

- Reference anchor: `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- Main task: Ortho `U` (Vertical) forecasting on `E32N34`
- Backbone/decoder: unchanged
- Enhancement: add two static channels
  - `elevation`
  - `slope`
- Static source used in this pilot: EGMS raw CSV `height` field, rasterized to the existing `64x64` grid and used as a terrain proxy
- Dataset root:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_staticterrain_e32n34`
- Dataset variant:
  - `joint_8ch_static_terrain`

## Leakage Controls

- Same Ireland tile set as the current anchor (`18` tiles)
- Same target tile and split protocol as the current anchor
- `E32N34` validation/test split unchanged
- Displacement normalization: training-period only
- Descriptor normalization: training-period only
- Static feature normalization: fit on the training tile pool only

## Input Channels

1. `disp`
2. `velocity`
3. `acceleration`
4. `day_sin`
5. `day_cos`
6. `time_mask`
7. `elevation`
8. `slope`

## Training

- Warm start from:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth`
- Checkpoint init adapted 6ch input weights to 8ch input
- Early stopping finished at epoch `64`
- Best epoch: `14`
- Best val loss: `0.06899704039096832`

## Results

### Current anchor

- RMSE: `1.565337`
- MAE: `1.022135`
- R²: `0.926408`
- RMSE@t+10: `1.737347`

### Round 13A (`6ch + elevation + slope`)

- RMSE: `1.564555`
- MAE: `1.021083`
- R²: `0.926481`
- RMSE@t+10: `1.734692`

## Delta vs anchor

- RMSE: `-0.000782`
- MAE: `-0.001052`
- R²: `+0.000073`
- RMSE@t+10: `-0.002655`

## Conclusion

Round 13A produced a small but consistent positive signal using the minimal static terrain enhancement. The gain is modest, but it improves overall RMSE, MAE, R², and long-horizon RMSE@t+10 at the same time, so this direction is worth keeping as a valid enhancement branch.

Because this pilot uses the EGMS raw `height` field as a terrain proxy rather than an external DEM product, the next stricter follow-up would be to replace the proxy with a true external DEM-derived `elevation + slope` stack and check whether the gain holds.
