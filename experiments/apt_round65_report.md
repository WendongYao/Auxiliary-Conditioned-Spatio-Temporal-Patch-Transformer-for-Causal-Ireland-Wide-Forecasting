# Round 6.5: Parameter-First Sweep on `APT-MultiScaleDenseDecoder-P4`

## Goal

Round 6.5 keeps the architecture fixed and only optimizes training and lightweight width/depth settings for:

- `APT-MultiScaleDenseDecoder-P4`

Fixed:

- `patch_size = 4`
- `decoder_mode = multiscale`
- `adaptive_graph = true`
- `temporal_dilations = (1, 2, 4)`
- `main_5ch` causal input
- `T_in = 10`, `T_out = 10`

Adjusted:

- effective batch size via gradient accumulation
- learning rate
- scheduler type
- warmup length
- dropout
- weight decay
- one compact width/depth rebalance

Selection score:

- `val_RMSE + 0.30 * val_RMSE@t+10`

---

## Sweep Setup

Total runs:

- `15`

Sweep root:

- `experiments_round65/seed_20260407`

Raw artifacts:

- [round65_summary.md](C:/Users/Jupyter/Desktop/TAES2026/experiments_round65/seed_20260407/round65_summary.md)
- [round65_summary.csv](C:/Users/Jupyter/Desktop/TAES2026/experiments_round65/seed_20260407/round65_summary.csv)
- [round65_summary.json](C:/Users/Jupyter/Desktop/TAES2026/experiments_round65/seed_20260407/round65_summary.json)

Code changes for Round 6.5:

- [config.py](C:/Users/Jupyter/Desktop/TAES2026/baseline_TASE/config.py)
- [training.py](C:/Users/Jupyter/Desktop/TAES2026/baseline_TASE/training.py)
- [run_round65_sweep.py](C:/Users/Jupyter/Desktop/TAES2026/baseline_TASE/scripts/run_round65_sweep.py)

---

## Anchor

Current reference model:

- `APT-MultiScaleDenseDecoder-P4`

Anchor metrics:

- test RMSE: `1.5999`
- test RMSE@t+10: `1.7836`

---

## Top 8 Configurations by Validation Score

| Rank | Run ID | Eff batch | LR | Scheduler | Warmup | Dropout | WD | Dim | Depth | Heads | Val RMSE | Val RMSE@t+10 | Test RMSE | Test RMSE@t+10 | Delta vs anchor RMSE |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `r65_08_warmcos_eff8_lr5e5` | 8 | `5e-5` | warmup+cosine | 5 | 0.10 | `1e-5` | 512 | 6 | 8 | 1.3672 | 1.5241 | 1.6115 | 1.7846 | +0.0116 |
| 2 | `r65_14_warmcos_eff8_lr1e4_warm10` | 8 | `1e-4` | warmup+cosine | 10 | 0.10 | `1e-5` | 512 | 6 | 8 | 1.3707 | 1.5318 | 1.6131 | 1.7912 | +0.0132 |
| 3 | `r65_09_warmcos_eff8_lr1p5e4` | 8 | `1.5e-4` | warmup+cosine | 5 | 0.10 | `1e-5` | 512 | 6 | 8 | 1.3705 | 1.5349 | 1.6103 | 1.7893 | +0.0104 |
| 4 | `r65_15_warmcos_eff8_lr1e4_dim384_depth8` | 8 | `1e-4` | warmup+cosine | 5 | 0.10 | `1e-5` | 384 | 8 | 6 | 1.3722 | 1.5366 | 1.6189 | 1.7983 | +0.0189 |
| 5 | `r65_04_warmcos_eff8_lr1e4` | 8 | `1e-4` | warmup+cosine | 5 | 0.10 | `1e-5` | 512 | 6 | 8 | 1.3741 | 1.5390 | 1.6161 | 1.7903 | +0.0162 |
| 6 | `r65_12_warmcos_eff8_lr1e4_wd5e6` | 8 | `1e-4` | warmup+cosine | 5 | 0.10 | `5e-6` | 512 | 6 | 8 | 1.3741 | 1.5390 | 1.6161 | 1.7903 | +0.0162 |
| 7 | `r65_13_warmcos_eff8_lr1e4_wd5e5` | 8 | `1e-4` | warmup+cosine | 5 | 0.10 | `5e-5` | 512 | 6 | 8 | 1.3741 | 1.5390 | 1.6161 | 1.7903 | +0.0162 |
| 8 | `r65_02_plateau_eff8_lr1e4` | 8 | `1e-4` | plateau | 0 | 0.10 | `1e-5` | 512 | 6 | 8 | 1.3758 | 1.5364 | 1.6262 | 1.8180 | +0.0263 |

---

## Main Findings

1. No configuration beat the anchor on single-seed test RMSE.
2. No configuration beat the anchor on single-seed test RMSE@t+10.
3. The best validation-score run was:
   - `r65_08_warmcos_eff8_lr5e5`
   - test RMSE `1.6115`
   - test RMSE@t+10 `1.7846`
4. The closest run to the anchor on overall RMSE was:
   - `r65_09_warmcos_eff8_lr1p5e4`
   - test RMSE `1.6103`
   - test RMSE@t+10 `1.7893`
5. Warmup+cosine with effective batch `8` consistently dominated the top of the validation ranking.
6. Effective batch `16` did not improve the model.
7. Lower dropout (`0.05` or `0.0`) did not help.
8. Weight decay changes around `1e-5` produced no meaningful gain.
9. The compact width/depth rebalance (`384 / depth 8 / heads 6`) did not outperform the base width/depth setup.

---

## Go / No-Go Decision

Round 6.5 does **not** trigger 3-seed expansion.

Reason:

- none of the 15 single-seed parameter configurations improved over the current anchor on the target test criteria:
  - overall RMSE
  - RMSE@t+10

Therefore the best APT line remains:

- `APT-MultiScaleDenseDecoder-P4`

---

## Conclusion

Round 6.5 confirms that the current APT line is already close to its local optimum under this architecture family.

Useful takeaway:

- if one training recipe is kept as a secondary note, `warmup+cosine` with effective batch `8` is the cleanest positive validation-side signal

But for the main result:

- the parameter sweep did not produce a new best model
- `APT-MultiScaleDenseDecoder-P4` remains the final best APT candidate
