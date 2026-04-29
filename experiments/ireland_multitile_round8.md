# Round 8: Nationwide Joint APT + Lightweight Target-Tile Adaptation

Target tile: `E32N34`

Anchor checkpoint:

- `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth`

All Round 8 runs:

- initialize from the nationwide joint checkpoint
- switch dataset variant to `target_6ch_time_mask`
- keep the nationwide `U`-only 6-channel protocol
- only train lightweight target-tile adaptation modules

## Reference

| Variant | Test RMSE | Test MAE | Test R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: |
| Joint-only anchor | 1.565337 | 1.022135 | 0.926408 | 1.737347 |
| Full fine-tune (`lr=2e-5`) | 1.566526 | 1.022240 | 0.926296 | 1.729094 |

## Round 8 screen

| Variant | Trainable params | Best epoch | Best val loss | Test RMSE | Test MAE | Test R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TileNorm (`apt_multiscale_tilenorm_p4_ireland_u_6ch`) | 23,040 | 120 | 0.091575 | 1.802395 | 1.176477 | 0.902430 | 2.253561 |
| FiLM (`apt_multiscale_film_p4_ireland_u_6ch`) | 184,064 | 13 | 0.069982 | 1.569046 | 1.025489 | 0.926058 | 1.743212 |
| Decoder-only adapter (`apt_multiscale_adapter_p4_ireland_u_6ch`) | 41,664 | 96 | 0.069786 | 1.565988 | 1.021923 | 0.926346 | 1.736019 |

## Extended TileNorm rerun

To verify whether the original TileNorm result was mainly limited by the short training schedule, we reran the same configuration with `max_epochs=300` in:

- `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round8_longrun\apt_multiscale_tilenorm_p4_ireland_u_6ch`

| Variant | Best epoch | Best val loss | Test RMSE | Test MAE | Test R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TileNorm (120 epochs) | 120 | 0.091575 | 1.802395 | 1.176477 | 0.902430 | 2.253561 |
| TileNorm (300 epochs) | 299 | 0.086364 | 1.756826 | 1.141328 | 0.907301 | 2.128772 |

## Interpretation

- `TileNorm` is a clear negative result in the current implementation. Updating decoder-side affine normalization alone is not enough for this target-tile adaptation setting.
- Increasing the TileNorm schedule from 120 to 300 epochs does improve it noticeably, but it still remains far behind the nationwide joint anchor and the other lightweight adaptation variants.
- `FiLM` is competitive, but still slightly worse than the joint-only anchor on both overall RMSE and `RMSE@t+10`.
- `Decoder-only adapter` is the strongest Round 8 variant:
  - it stays effectively tied with the joint-only anchor on overall RMSE
  - it slightly improves MAE and `RMSE@t+10` over the joint-only anchor
  - it gives a cleaner trade-off than full fine-tuning, which improved `t+10` more strongly but slightly worsened overall RMSE

## Current decision

The nationwide mainline remains:

- `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch` with joint training

The most promising lightweight adaptation path for any follow-up seed validation is:

- `APT joint + decoder-only adapter`
