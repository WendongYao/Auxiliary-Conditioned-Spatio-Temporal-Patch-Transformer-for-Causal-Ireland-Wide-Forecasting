# Baseline Main Table (5ch causal input)

All models below were retrained under the same causal forecasting protocol and evaluated on the same test partition.

| Model | Input channels | Reproducible checkpoint | RMSE | MAE | R^2 | RMSE@t+1 | RMSE@t+10 |
|---|---|---|---:|---:|---:|---:|---:|
| Persistence | 5ch causal input | Rule-based | 1.8302 | 1.1607 | 0.8994 | 0.9222 | 2.1508 |
| Linear Extrapolation | 5ch causal input | Rule-based | 1.7779 | 1.1289 | 0.9051 | 1.4234 | 2.0734 |
| Seasonal Naive | 5ch causal input | Rule-based | 3.5756 | 2.0054 | 0.6160 | 3.5917 | 3.5783 |
| CNN-LSTM | 5ch causal input | Yes | 2.1478 | 1.3126 | 0.8615 | 1.9379 | 2.5819 |
| ConvLSTM | 5ch causal input | Yes | 2.5560 | 1.1389 | 0.8038 | 2.3458 | 2.6901 |
| AC-STGCN | 5ch causal input | Yes | 1.6426 | 1.0611 | 0.9190 | 1.2701 | 1.7972 |
| AC-STAEformer | 5ch causal input | Yes | 2.3690 | 1.1253 | 0.8314 | 2.1329 | 2.4991 |
| APT | 5ch causal input | Yes | 1.5999 | 1.0561 | 0.9231 | 1.2585 | 1.7836 |

The `APT` row now reports the best optimized APT variant: `APT-MultiScaleDenseDecoder-P4`.
The separate 3-seed stability report is documented in `experiments/apt_round5_report.md`.

Artifact paths:

- Persistence: `C:\Users\Jupyter\Desktop\TAES2026\experiments\persistence`
- Linear Extrapolation: `C:\Users\Jupyter\Desktop\TAES2026\experiments\linear_extrapolation`
- Seasonal Naive: `C:\Users\Jupyter\Desktop\TAES2026\experiments\seasonal_naive`
- CNN-LSTM: `C:\Users\Jupyter\Desktop\TAES2026\experiments\cnn_lstm_5ch\best_model.pth`
- ConvLSTM: `C:\Users\Jupyter\Desktop\TAES2026\experiments\convlstm_5ch\best_model.pth`
- AC-STGCN: `C:\Users\Jupyter\Desktop\TAES2026\experiments\ac_stgcn_5ch\best_model.pth`
- AC-STAEformer: `C:\Users\Jupyter\Desktop\TAES2026\experiments\ac_staeformer_5ch\best_model.pth`
- APT: `C:\Users\Jupyter\Desktop\TAES2026\experiments_round5_screen\seed_20260407\apt_multiscale_decoder_p4_5ch\best_model.pth`
