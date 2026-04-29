# Round 13C: External DEM + Imperviousness

## Setup

- Reference anchor: `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- Main task: Ortho `U` (Vertical) forecasting on `E32N34`
- Backbone/decoder: unchanged
- Enhancement: add three static channels
  - `elevation`
  - `slope`
  - `imperviousness_density`
- Static sources used in this round:
  - external Copernicus DEM from Earth Engine `COPERNICUS/DEM/GLO30`
  - Copernicus CLMS imperviousness from WMS layer `HRL_NVLCC_IMD_10m`
- Processed dataset root:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_externaldem_impervious_e32n34`
- Dataset variant:
  - `joint_9ch_static_terrain_impervious`

## Leakage Controls

- Same Ireland tile set as the current anchor (`18` tiles)
- Same target tile and split protocol as the current anchor
- `E32N34` validation/test split unchanged
- Displacement normalization: training-period only
- Descriptor normalization: training-period only
- Static feature normalization: fit on the training tile pool only
- External DEM coverage verified for all `18/18` tiles with no proxy fallback
- External imperviousness coverage verified for all `18/18` tiles

## Input Channels

1. `disp`
2. `velocity`
3. `acceleration`
4. `day_sin`
5. `day_cos`
6. `time_mask`
7. `elevation`
8. `slope`
9. `imperviousness`

## Training

- Warm start from:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth`
- Input projection adapted from `6ch -> 9ch`
- Training run timed out at epoch `33`, but checkpointing remained intact
- Best checkpoint:
  - epoch `22`
  - best val loss `0.06849002093076706`
- Latest checkpoint for optional resume:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round13c\apt_multiscale_decoder_p4_ireland_u_6ch\last_checkpoint.pth`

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

### Round 13B (external DEM `elevation + slope`)

- RMSE: `1.565698`
- MAE: `1.021902`
- R²: `0.926374`
- RMSE@t+10: `1.737319`

### Round 13C (external DEM + imperviousness)

- RMSE: `1.569726`
- MAE: `1.022847`
- R²: `0.925994`
- RMSE@t+10: `1.743063`

## Delta vs anchor

- RMSE: `+0.004389`
- MAE: `+0.000711`
- R²: `-0.000414`
- RMSE@t+10: `+0.005716`

## Conclusion

Round 13C does not support continuing the static exogenous branch. After adding `imperviousness_density` on top of true external DEM-derived `elevation + slope`, the best checkpoint is worse than the current `6ch` anchor on overall RMSE, MAE, R², and long-horizon RMSE.

This means the small terrain signal observed in Round 13A/13B does not scale into a stronger gain when a built-up proxy is added. Under the current Ireland-wide `U-only` forecasting protocol, the static enhancement branch has likely reached its practical ceiling. The most defensible next step is to stop new modeling experiments and move to ablation synthesis and writing, keeping:

- the nationwide `6ch` anchor as the mainline single model
- Round 13A as a small positive terrain proxy pilot
- Round 13B/13C as evidence that external static layers do not overturn the mainline result
