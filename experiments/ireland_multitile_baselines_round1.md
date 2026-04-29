# Ireland-Wide Baselines Round 1

## Setting

- Dataset root:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_joint_e32n34`
- Variant:
  - `joint_6ch_time_mask`
- Target evaluation tile:
  - `E32N34`
- Component:
  - `U`

## Baselines

| Model | Experiment Dir | Test RMSE | Test R^2 | Test RMSE@t+10 |
|---|---|---:|---:|---:|
| Persistence | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_baselines\persistence` | 1.8302 | 0.8994 | 2.1508 |
| Linear Extrapolation | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_baselines\linear_extrapolation` | 1.7779 | 0.9051 | 2.0734 |
| Seasonal Naive | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_baselines\seasonal_naive` | 3.5756 | 0.6160 | 3.5783 |
| CNN-LSTM | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_baselines\cnn_lstm_5ch` | 2.2138 | 0.8528 | 2.3164 |
| ConvLSTM* | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_baselines\convlstm_5ch` | 2.2692 | 0.8453 | 2.4502 |
| AC-STGCN | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_baselines\ac_stgcn_5ch` | 1.6186 | 0.9213 | 1.8453 |
| AC-STAEformer* | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_baselines_complete_run2\ac_staeformer_5ch` | 2.5751 | 0.8008 | 2.7849 |

## APT Reference

| Model | Experiment Dir | Test RMSE | Test R^2 | Test RMSE@t+10 |
|---|---|---:|---:|---:|
| APT joint training | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch` | 1.5653 | 0.9264 | 1.7373 |
| APT joint + fine-tune (`lr=5e-5`) | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_finetune\apt_multiscale_decoder_p4_ireland_u_6ch` | 1.5687 | 0.9261 | 1.7328 |
| APT joint + fine-tune (`lr=2e-5`) | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_finetune_lr2e5\apt_multiscale_decoder_p4_ireland_u_6ch` | 1.5665 | 0.9263 | 1.7291 |

## Takeaway

- Ireland-wide joint APT remains the best overall model in the current nationwide setting.
- AC-STGCN is the strongest baseline in this first nationwide round.
- Fine-tuning helps long-horizon RMSE slightly, but joint-only APT is still the best on overall RMSE.

\* `ConvLSTM` and `AC-STAEformer` are reported from the best checkpoint produced before the training command hit tool time limits. Their saved checkpoints were evaluated cleanly on the same validation/test split.
