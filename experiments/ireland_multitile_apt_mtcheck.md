# Ireland-Wide APT MT-Check

## Setting

- Dataset:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_joint_e32n34`
- Variant:
  - `joint_6ch_time_mask`
- Component:
  - `U`
- Evaluation target:
  - `E32N34`
- Seed:
  - `20260407`

## Compared APT Variants

| Variant | Experiment Dir | Best Epoch | Best Val Loss | Test RMSE | Test R^2 | Test RMSE@t+10 | Status |
|---|---|---:|---:|---:|---:|---:|---|
| APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch` | 61 | 0.069340 | 1.5653 | 0.9264 | 1.7373 | complete |
| APT-Res-GraphBias-Adaptive-TCN-P4-Ireland-U-6ch | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_recheck\apt_res_graphbias_adaptive_tcn_p4_ireland_u_6ch` | 34 | 0.074995 | 1.5970 | 0.9234 | 1.8023 | best-checkpoint evaluated |
| APT-MultiScaleDenseDecoder-ConvStem-P4-Ireland-U-6ch | `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_recheck\apt_multiscale_convstem_p4_ireland_u_6ch` | 27 | 0.072505 | 1.5994 | 0.9232 | 1.7965 | best-checkpoint evaluated |

## Conclusion

- In the Ireland-wide harmonized multi-tile setting, `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch` remains the best APT family variant in this round.
- Neither `GraphBias-Adaptive-TCN` nor `MultiScale + ConvStem` beats the current nationwide anchor on overall RMSE or long-horizon RMSE.
- Therefore, the current nationwide APT mainline can remain centered on:
  - `APT-MultiScaleDenseDecoder-P4 + Ireland-wide harmonized joint training`

## Note

- The two re-check candidates were evaluated from the saved best checkpoint produced before the training command hit tool time limits.
- They are still useful for ranking comparison, but they are not full early-stopped runs.
