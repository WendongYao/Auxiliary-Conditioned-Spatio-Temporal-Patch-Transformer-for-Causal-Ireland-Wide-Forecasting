# Ireland-wide Round 10-B: Test-Time Lightweight Adaptation

## Goal

Evaluate whether the nationwide APT family benefits from lightweight test-time adaptation on the target tile without touching future labels.

The tested recipe is:

- base architecture: `APT-MultiScaleDenseDecoder-Adapter-P4-Ireland-U-6ch`
- initialization: Round-8 decoder-only adapter checkpoint
- frozen backbone at test time
- only `decoder_adapter` parameters updated
- self-supervised objective: masked history reconstruction implemented by setting `fut_times = hist_times`
- target split: `target_6ch_time_mask` (`E32N34`)

## Reference

| Model | RMSE | MAE | R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: |
| Nationwide joint anchor | 1.565337 | 1.022135 | 0.926408 | 1.737347 |
| Round-8 adapter (no TTA) | 1.565988 | 1.021923 | 0.926346 | 1.736019 |

## Round 10-B Matrix

| Variant | Steps | Mask ratio | RMSE | MAE | R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `steps=1, mr=0.15` | 1 | 0.15 | 1.565848 | 1.021778 | 0.926360 | 1.736220 |
| `steps=1, mr=0.25` | 1 | 0.25 | 1.565844 | 1.021775 | 0.926360 | 1.736191 |
| `steps=3, mr=0.15` | 3 | 0.15 | 1.565718 | 1.021594 | 0.926372 | 1.736758 |
| `steps=3, mr=0.25` | 3 | 0.25 | 1.565701 | 1.021577 | 0.926373 | 1.736658 |

## Best Run

- best overall TTA run: `steps=3, mask_ratio=0.25`
- experiment dir: `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round10b\apt_tta_adapter_steps3_mr025`
- RMSE `1.565701`
- MAE `1.021577`
- R2 `0.926373`
- RMSE@t+10 `1.736658`

## Interpretation

Round 10-B gives a small but coherent signal:

- test-time adaptation improves the Round-8 adapter baseline on overall RMSE and MAE
- test-time adaptation does **not** beat the nationwide joint anchor on overall RMSE
- the best TTA run is still effectively a near-tie with the anchor

So the current verdict is:

- **not** a clean mainline replacement for the nationwide joint anchor
- **yes** as evidence that lightweight test-time calibration is directionally plausible
- the current gain is still too small to justify replacing the anchor as the main single-model result

## Decision

- keep the single-model mainline as `apt_multiscale_decoder_p4_ireland_u_6ch`
- keep Round 10-B as a lightweight adaptation side result
- if this line is revisited, the next logical follow-up is:
  - smaller TTA learning rate
  - 5 adaptation steps
  - or a cleaner reconstruction head instead of reusing the forecasting head with `fut_times = hist_times`
