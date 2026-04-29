# Ireland-wide Round 11.5: Stronger `U+E` 9-Channel APT

## Goal

Upgrade the previous `U+E` experiment from the minimal 7-channel setting to a stronger 9-channel setting:

- `disp_u`
- `velocity_u`
- `acceleration_u`
- `disp_e`
- `velocity_e`
- `acceleration_e`
- `day_sin`
- `day_cos`
- `time_mask`

The main question is whether the East-West component `E` becomes genuinely useful once its own kinematic descriptors are also exposed to the model.

## New Infrastructure

This round also adds resumable deep training:

- every epoch now saves `last_checkpoint.pth`
- checkpoints include:
  - model weights
  - optimizer state
  - scheduler state
  - best validation loss
  - early-stopping counter
- training can resume with:
  - `--resume-checkpoint <path-to-last_checkpoint.pth>`

Resume was smoke-tested successfully on the 9-channel `U-only` run.

## Data

- dataset root: `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_ue9_joint_e32n34`
- joint variant: `joint_9ch_ue`
- target tile: `E32N34`
- tiles: `18`
- joint train samples: `3996`

## Important Training Note

These are still **single-seed quick-screen runs**.

Both formal 9-channel jobs were launched with the normal training recipe, but the shell runtime hit the time limit before natural early stopping. Because resumable checkpoints are now available, both runs were evaluated from the saved `best_model.pth` checkpoints and can be continued later from `last_checkpoint.pth`.

## Comparison Table

| Variant | Best epoch | Best val loss | Test RMSE | Test MAE | Test R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nationwide anchor `U-only` 6ch | 61 | 0.069340 | 1.565337 | 1.022135 | 0.926408 | 1.737347 |
| Round 11 7ch `U+E` input, `U-only` head | 37 | 0.069259 | 1.575222 | 1.026355 | 0.925475 | 1.746258 |
| Round 11 7ch `U+E` multitask | 63 | 0.106215 | 1.582302 | 1.032830 | 0.924804 | 1.740968 |
| Round 11.5 9ch `U+E` input, `U-only` head | 50 | 0.069759 | 1.583508 | 1.033624 | 0.924689 | 1.760125 |
| Round 11.5 9ch `U+E` multitask | 37 | 0.104361 | 1.576086 | 1.030323 | 0.925393 | 1.748909 |

## Interpretation

The stronger 9-channel setting gives a mixed result:

- adding `vel_e` and `acc_e` does **not** help the `U-only` control branch
- the 9-channel multitask branch is better than the older 7-channel multitask branch:
  - RMSE: `1.576086` vs `1.582302`
  - R2: `0.925393` vs `0.924804`
- but it still does **not** beat the nationwide anchor
- and it also does **not** beat the simpler 7-channel `U+E` input / `U-only` control

So the current best reading is:

- `E` still has not shown a clean positive contribution to the main `U` forecasting objective
- richer `E` dynamics make the multitask variant less bad than before
- but the line still remains below the main nationwide `U-only` anchor

## Resumable Checkpoints

Current resume points:

- `U-only 9ch`:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round11_5\apt_multiscale_decoder_p4_ireland_ue9_u\last_checkpoint.pth`
- `multitask 9ch`:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round11_5\apt_multiscale_decoder_p4_ireland_ue9_multitask\last_checkpoint.pth`

Example resume command:

```powershell
C:\Users\Jupyter\anaconda3\envs\py311\python.exe -m baseline_TASE.scripts.train_deep_model `
  --model apt_multiscale_decoder_p4_ireland_ue9_multitask `
  --experiments-root C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round11_5 `
  --resume-checkpoint C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round11_5\apt_multiscale_decoder_p4_ireland_ue9_multitask\last_checkpoint.pth
```

## Decision

- keep the single-model mainline as:
  - `apt_multiscale_decoder_p4_ireland_u_6ch`
- do **not** expand the current 9-channel `U+E` line to 3 seeds yet
- if this branch is revisited, the most sensible next step is:
  - continue the current 9-channel multitask run from `last_checkpoint.pth` until natural early stopping
  - then re-check whether the longer run can close the remaining gap to the anchor
