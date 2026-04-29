# Round 9.5 and Score-Pushing Follow-up

## Goal

This follow-up targeted two directions suggested after Round 9 / 9.1:

1. make masked pretraining more architecture-aligned by switching from single-scale reconstruction to **multi-scale reconstruction**
2. test a low-risk score-pushing route through **prediction ensemble** and **model soup**

All experiments remain based on the same nationwide mainline:

- `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- Ireland-wide harmonized joint training
- `U` only
- 6-channel input with `time_mask`

## Round 9.5: Multi-scale masked pretraining pilot

### Setup

- Pretraining data: Ireland-wide `joint_6ch_time_mask`, train-period-only
- Reconstruction target: `disp` only
- Mask ratio: `0.65`
- Reconstruction mode: `multiscale`
- Budget:
  - pretrain `20 epoch`
  - forecasting fine-tune `15 epoch`

### Runs

- Pretraining:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round95_pretrain\apt_masked_pretrain_mr065_multiscale`
  - completed normally at `20 / 20 epoch`
  - best epoch `17`
  - best val loss `0.403014`

- Forecasting warm-start fine-tune:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round95_finetune_15ep\apt_multiscale_decoder_p4_ireland_u_6ch`
  - completed normally at `15 / 15 epoch`
  - best epoch `13`
  - best val loss `0.079411`

### Comparison against previous low-budget masked pretraining

| Variant | Pretrain objective | Pretrain best val loss | Fine-tune best val loss | Test RMSE | Test MAE | Test R2 | RMSE@t+10 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Round 9.1 (`mr=0.65`) | single-scale disp reconstruction | 0.444538 | 0.078462 | 1.647482 | 1.072222 | 0.918481 | 1.902590 |
| Round 9.5 (`mr=0.65`) | **multi-scale** disp reconstruction | **0.403014** | 0.079411 | 1.666697 | 1.086750 | 0.916568 | 1.931186 |

### Interpretation

- Multi-scale masked pretraining **does** optimize the pretraining objective better than the previous single-scale reconstruction under the same budget.
- However, this benefit does **not** transfer to downstream forecasting yet.
- At the current low budget, Round 9.5 is still a **negative downstream result** relative to both:
  - the nationwide joint anchor
  - the previous single-scale Round 9.1 pilot

This supports a narrower conclusion:

- the issue is probably **not** that the masked objective is entirely misaligned
- the issue is more likely that the current pretraining / fine-tuning budget is still too small to reveal transfer gains

## Pairwise prediction ensemble

Search directory:

- `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_ensemble\nationwide_apt_pairwise_ensemble`

Candidates:

- `joint_anchor`
- `adapter`
- `film`
- `finetune_lr2e5`

Selection rule:

- validation score = `RMSE + 0.30 * RMSE@t+10`

### Best pairwise prediction ensemble

- members: `joint_anchor + finetune_lr2e5`
- weights: `0.5 / 0.5`
- test RMSE: `1.561904`
- test MAE: `1.018946`
- test R2: `0.926730`
- test RMSE@t+10: `1.726965`

### Comparison with current anchor

| Variant | Test RMSE | Test MAE | Test R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: |
| Nationwide joint anchor | 1.565337 | 1.022135 | 0.926408 | 1.737347 |
| Best pairwise prediction ensemble | **1.561904** | **1.018946** | **0.926730** | **1.726965** |

This is a real positive signal:

- no architecture changes
- no extra training
- just combining two already-trained nationwide checkpoints
- consistent improvement on overall RMSE, MAE, R2, and long-horizon RMSE

## Pairwise model soup

Search directory:

- `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_soup\nationwide_anchor_finetune_pairwise_soup`

Soup pair:

- nationwide joint anchor
- nationwide fine-tune (`lr=2e-5`)

Only same-architecture checkpoints were souped.

### Best soup

- weights: `0.4 / 0.6` (`anchor / fine-tune`)
- test RMSE: `1.562757`
- test MAE: `1.019580`
- test R2: `0.926650`
- test RMSE@t+10: `1.728198`

### Comparison with current anchor

| Variant | Test RMSE | Test MAE | Test R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: |
| Nationwide joint anchor | 1.565337 | 1.022135 | 0.926408 | 1.737347 |
| Best pairwise soup | **1.562757** | **1.019580** | **0.926650** | **1.728198** |

The soup is slightly weaker than the prediction ensemble, but it still improves over the current single checkpoint while keeping inference cost unchanged.

## Current conclusion

### For the main single-model story

The mainline model is still:

- `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch` with nationwide joint training

Round 9.5 does not displace it.

### For best-number score pushing

The strongest quick win so far is:

- **pairwise prediction ensemble**
  - `joint_anchor + finetune_lr2e5`
  - `0.5 / 0.5`

If a single deployed checkpoint is preferred, then:

- **pairwise model soup**
  - anchor / fine-tune = `0.4 / 0.6`

is currently the cleanest no-extra-inference upgrade.

## Recommended next step

If continuing this line, the best order is:

1. keep `ensemble / soup` as the immediate score-pushing result
2. only revisit masked pretraining with a **much larger budget**
   - `100+` pretrain epochs
   - full forecasting fine-tuning schedule
   - likely keep `mr=0.65`
3. do not spend more budget on short masked-pretraining pilots
