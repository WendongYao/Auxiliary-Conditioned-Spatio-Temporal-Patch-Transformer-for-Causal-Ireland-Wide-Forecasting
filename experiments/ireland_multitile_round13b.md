# Round 13B: External DEM-derived Elevation + Slope

## Setup

- Reference anchor: `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- Main task: Ortho `U` (Vertical) forecasting on `E32N34`
- Backbone/decoder: unchanged
- Enhancement: add two static channels
  - `elevation`
  - `slope`
- Static source used in this round:
  - external Copernicus DEM downloaded from Earth Engine `COPERNICUS/DEM/GLO30`
- Raw DEM root:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\raw\static\cop_dem`
- Processed dataset root:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_externaldem_e32n34`
- Dataset variant:
  - `joint_8ch_static_terrain`

## Leakage Controls

- Same Ireland tile set as the current anchor (`18` tiles)
- Same target tile and split protocol as the current anchor
- `E32N34` validation/test split unchanged
- Displacement normalization: training-period only
- Descriptor normalization: training-period only
- Static feature normalization: fit on the training tile pool only
- External DEM coverage verified for all `18/18` tiles with no proxy fallback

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
- Input projection adapted from `6ch -> 8ch`
- Training finished by early stopping at epoch `64`
- Best epoch: `14`
- Best val loss: `0.06891866028308868`

## Results

### Current anchor

- RMSE: `1.565337`
- MAE: `1.022135`
- R²: `0.926408`
- RMSE@t+10: `1.737347`

### Round 13A (`height` proxy terrain)

- RMSE: `1.564555`
- MAE: `1.021083`
- R²: `0.926481`
- RMSE@t+10: `1.734692`

### Round 13B (external DEM-derived `elevation + slope`)

- RMSE: `1.565698`
- MAE: `1.021902`
- R²: `0.926374`
- RMSE@t+10: `1.737319`

## Delta vs anchor

- RMSE: `+0.000361`
- MAE: `-0.000233`
- R²: `-0.000034`
- RMSE@t+10: `-0.000028`

## Conclusion

Round 13B shows that replacing the proxy terrain channels with true external DEM-derived `elevation + slope` preserves the small positive terrain signal on MAE and long-horizon error, but it does not improve the overall RMSE over the current anchor. In other words, the external DEM version is effectively a near-tie with the `6ch` anchor, and it is weaker than the Round 13A `height`-proxy pilot.

The most plausible interpretation is that static terrain information is mildly helpful, but the gain is too small to become a new mainline on this task. The current mainline model should therefore remain the nationwide `6ch U-only` anchor, while Round 13A/13B can be retained as minor enhancement evidence rather than a primary result.
