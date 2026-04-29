# Round 10-C: Domain-matched Remote-Sensing Masked Pretraining 2.0

## Setting

- Backbone anchor: `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- Protocol: `C-Fair`
- Pretraining pool: Ireland-wide Ortho, training-period-only samples
- Encoder input: 6ch (`disp`, `velocity`, `acceleration`, `day_sin`, `day_cos`, `time_mask`)
- Reconstruction target: `disp` only
- Pretraining decoder: multi-scale masked reconstruction
- Fine-tuning: normal nationwide forecasting schedule with resume checkpoints enabled

## Pretraining runs

| Run | Mask ratio | Max epochs | Completed epochs | Best val recon loss |
| --- | ---: | ---: | ---: | ---: |
| `apt_masked_pretrain_r10c_cf_mr075_ms100` | 0.75 | 100 | 100 | 0.358736 |
| `apt_masked_pretrain_r10c_cf_mr065_ms100` | 0.65 | 100 | 85 (early stop) | 0.339515 |

## Forecasting fine-tune results

Anchor:

- experiment: `experiments_multitile_joint/apt_multiscale_decoder_p4_ireland_u_6ch`
- test RMSE: `1.565337`
- test MAE: `1.022135`
- test R2: `0.926408`
- test RMSE@t+10: `1.737347`

Round 10-C `mr=0.75`:

- pretrain: `experiments_multitile_round10c_pretrain/apt_masked_pretrain_r10c_cf_mr075_ms100`
- fine-tune: `experiments_multitile_round10c_finetune_mr075/apt_multiscale_decoder_p4_ireland_u_6ch`
- best fine-tune epoch: `63`
- best val loss: `0.069982`
- stopped at epoch: `113` (early stop)
- test RMSE: `1.575358`
- test MAE: `1.030494`
- test R2: `0.925462`
- test RMSE@t+10: `1.755584`

Round 10-C `mr=0.65`:

- pretrain: `experiments_multitile_round10c_pretrain/apt_masked_pretrain_r10c_cf_mr065_ms100`
- fine-tune: `experiments_multitile_round10c_finetune_mr065/apt_multiscale_decoder_p4_ireland_u_6ch`
- best fine-tune epoch: `95`
- best val loss: `0.069854`
- stopped at epoch: `145` (early stop)
- test RMSE: `1.570993`
- test MAE: `1.029997`
- test R2: `0.925875`
- test RMSE@t+10: `1.727464`

## Main conclusions

1. `mr=0.65` is the better Round 10-C configuration under the current `C-Fair` setup.
   - It achieves lower pretraining reconstruction loss than `mr=0.75`.
   - It also achieves better downstream forecasting metrics than `mr=0.75`.

2. Round 10-C does **not** beat the current nationwide single-model anchor on overall RMSE.
   - Anchor RMSE: `1.565337`
   - Best Round 10-C RMSE (`mr=0.65`): `1.570993`

3. Round 10-C `mr=0.65` does show a positive long-horizon signal.
   - Anchor RMSE@t+10: `1.737347`
   - Round 10-C `mr=0.65` RMSE@t+10: `1.727464`

4. Current interpretation:
   - Domain-matched masked pretraining 2.0 is still not a net win on overall forecasting error.
   - However, with a stronger pretraining schedule, the `mr=0.65` branch begins to help the hardest horizon.
   - So this line remains an enhancement candidate for long-horizon improvement, but not the new mainline model.

## Current model status

- Current best single model remains: `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- Current best Round 10-C branch: `C-Fair / mr=0.65 / multi-scale masked pretraining`
