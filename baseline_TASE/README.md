# baseline_TASE

This project rebuilds the baseline comparison stack around the new causal forecasting dataset protocol.

Key guarantees:

- Uses `data/processed/causal_forecasting_E32N34/main_5ch` as the default training/evaluation input.
- Keeps the fixed 5-channel ordering: `disp`, `velocity`, `acceleration`, `day_sin`, `day_cos`.
- Writes reproducible experiment outputs under `experiments/<model_name>/`.
- Evaluates every model on the same test partition with the same inverse-normalized displacement metrics.

Rule-based baselines:

```bash
conda run -n py311 python -m baseline_TASE.scripts.run_rule_baseline --model persistence
conda run -n py311 python -m baseline_TASE.scripts.run_rule_baseline --model linear_extrapolation
conda run -n py311 python -m baseline_TASE.scripts.run_rule_baseline --model seasonal_naive
```

Deep baselines:

```bash
conda run -n py311 python -m baseline_TASE.scripts.train_deep_model --model cnn_lstm_5ch
conda run -n py311 python -m baseline_TASE.scripts.train_deep_model --model convlstm_5ch
conda run -n py311 python -m baseline_TASE.scripts.train_deep_model --model ac_stgcn_5ch
conda run -n py311 python -m baseline_TASE.scripts.train_deep_model --model ac_staeformer_5ch
conda run -n py311 python -m baseline_TASE.scripts.train_deep_model --model apt_5ch_main
```
