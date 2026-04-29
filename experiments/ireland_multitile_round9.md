# Round 9 / 9.1: Ireland-wide Masked Pretraining + Forecasting Fine-tuning

## Setup

- Pretraining data: `Ireland-wide`, `joint_6ch_time_mask`, train-period-only samples
- Input: `U`-only nationwide harmonized 6-channel input
- Pretraining objective: masked spatio-temporal reconstruction
- Reconstruction target: `disp` only
- Mask ratios compared: `0.75` and `0.65`

## Runs

### Masked pretraining (`mask_ratio=0.75`)

- Directory:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round9_pretrain\apt_masked_pretrain_mr075_disp`
- Status:
  - completed normally at `epoch 20 / 20`
- Best checkpoint:
  - `epoch 20`
  - `best val loss = 0.580429`

### Forecasting warm-start fine-tuning (`mask_ratio=0.75`)

- Initialization checkpoint:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round9_pretrain\apt_masked_pretrain_mr075_disp\best_model.pth`
- Directory:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round9_finetune_15ep\apt_multiscale_decoder_p4_ireland_u_6ch`
- Status:
  - completed normally at `epoch 15 / 15`
- Best checkpoint:
  - `epoch 15`
  - `best val loss = 0.078348`

### Masked pretraining (`mask_ratio=0.65`)

- Directory:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round9_pretrain\apt_masked_pretrain_mr065_disp`
- Status:
  - completed normally at `epoch 20 / 20`
- Best checkpoint:
  - `epoch 20`
  - `best val loss = 0.444538`

### Forecasting warm-start fine-tuning (`mask_ratio=0.65`)

- Initialization checkpoint:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round9_pretrain\apt_masked_pretrain_mr065_disp\best_model.pth`
- Directory:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round9_finetune_15ep_mr065\apt_multiscale_decoder_p4_ireland_u_6ch`
- Status:
  - completed normally at `epoch 15 / 15`
- Best checkpoint:
  - `epoch 15`
  - `best val loss = 0.078462`

## Comparison

| Variant | Test RMSE | Test MAE | Test R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: |
| Nationwide joint anchor | 1.565337 | 1.022135 | 0.926408 | 1.737347 |
| Full fine-tune (`lr=2e-5`) | 1.566526 | 1.022240 | 0.926296 | 1.729094 |
| Round 8 decoder-only adapter | 1.565988 | 1.021923 | 0.926346 | 1.736019 |
| Round 9 masked pretrain (`mr=0.75`) + 15-epoch forecasting fine-tune | 1.647919 | 1.072004 | 0.918438 | 1.901422 |
| Round 9.1 masked pretrain (`mr=0.65`) + 15-epoch forecasting fine-tune | 1.647482 | 1.072222 | 0.918481 | 1.902590 |

## Low-budget mask-ratio comparison

At the same small budget (`20` pretrain epochs + `15` forecasting fine-tune epochs):

| Setting | Pretrain best val loss | Fine-tune best val loss | Test RMSE | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: |
| `mr=0.75` | 0.580429 | 0.078348 | 1.647919 | 1.901422 |
| `mr=0.65` | 0.444538 | 0.078462 | 1.647482 | 1.902590 |

## Interpretation

- In the current implementation, masked pretraining does learn a meaningful reconstruction objective, as the validation reconstruction loss keeps dropping throughout pretraining.
- At the same small budget, `mask_ratio=0.65` reconstructs substantially better than `0.75` during pretraining, and is marginally better on downstream RMSE.
- However, neither low-budget variant currently improves the downstream forecasting result.
- Relative to the nationwide joint anchor, the current Round 9 / 9.1 runs are worse on:
  - overall RMSE
  - MAE
  - R2
  - RMSE@t+10

## Current decision

- The nationwide mainline remains:
  - `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch` with joint training
- Round 9 / 9.1, in their current `disp-only reconstruction`, `20-epoch pretrain + 15-epoch forecasting fine-tune` form, are negative results.
- If this line is revisited later, the next rational changes would be:
  - longer pretraining (`100+` epochs) before drawing conclusions
  - restoring the normal nationwide forecasting fine-tuning schedule
  - prioritizing `mask_ratio=0.65` over `0.75` for the next longer run
  - a more forecasting-aligned masked objective such as ST-MTM-lite trend/residual reconstruction
