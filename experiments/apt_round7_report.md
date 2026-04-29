# Round 7: SSM Temporal Branch Follow-up

## Goal

Round 7 keeps the current best APT spatial path fixed and tests whether a stronger temporal modeling branch can reduce the remaining long-horizon error.

Anchor:

- `APT-MultiScaleDenseDecoder-P4`

Fixed:

- linear base forecast
- shifted local attention
- adaptive graph bias
- multi-scale dense decoder
- `P4` patch resolution
- `main_5ch` causal protocol

Round 7 changes:

1. replace the temporal TCN branch with an SSM branch
2. optionally add tail-only refinement
3. optionally add differential loss

This Round 7 rerun uses:

- `batch_size = 16`

Artifacts:

- [round7_summary.md](C:/Users/Jupyter/Desktop/TAES2026/experiments_round7_bs16/seed_20260407/round7_summary.md)
- [round7_summary.csv](C:/Users/Jupyter/Desktop/TAES2026/experiments_round7_bs16/seed_20260407/round7_summary.csv)
- [round7_summary.json](C:/Users/Jupyter/Desktop/TAES2026/experiments_round7_bs16/seed_20260407/round7_summary.json)

---

## Anchor

Current best APT reference:

- test RMSE: `1.5999`
- test RMSE@t+10: `1.7836`
- val RMSE: `1.3729`
- val RMSE@t+10: `1.5507`

---

## Round 7 Results (`seed = 20260407`, `batch_size = 16`)

| Rank | Stage | Variant | SSM state | Expand | Tail refine | Diff loss | Val RMSE | Val RMSE@t+10 | Test RMSE | Test RMSE@t+10 | Delta vs anchor RMSE | Delta vs anchor RMSE@t+10 |
|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | A | `r7a_ssm_s32_e1` | 32 | 1 | No | No | 1.3775 | 1.5462 | 1.6292 | 1.7968 | +0.0293 | +0.0131 |
| 2 | A | `r7a_ssm_s16_e1` | 16 | 1 | No | No | 1.3816 | 1.5499 | 1.6224 | 1.7817 | +0.0225 | -0.0020 |
| 3 | C | `r7c_diff_loss` | 32 | 1 | No | Yes | 1.3825 | 1.5485 | 1.6266 | 1.7969 | +0.0267 | +0.0132 |
| 4 | A | `r7a_ssm_s32_e2` | 32 | 2 | No | No | 1.3827 | 1.5499 | 1.6257 | 1.7954 | +0.0258 | +0.0117 |
| 5 | B | `r7b_tail_refine` | 32 | 1 | Yes | No | 1.3877 | 1.5605 | 1.6340 | 1.8182 | +0.0341 | +0.0346 |
| 6 | A | `r7a_ssm_s16_e2` | 16 | 2 | No | No | 1.3886 | 1.5594 | 1.6319 | 1.8072 | +0.0320 | +0.0236 |

---

## Training Log Summary

| Variant | Epochs Logged | Best Epoch | Best Val Loss |
|---|---:|---:|---:|
| `r7a_ssm_s16_e1` | 317 | 287 | 0.079992 |
| `r7a_ssm_s16_e2` | 278 | 248 | 0.080726 |
| `r7a_ssm_s32_e1` | 347 | 317 | 0.079465 |
| `r7a_ssm_s32_e2` | 287 | 257 | 0.080079 |
| `r7b_tail_refine` | 297 | 267 | 0.146968 |
| `r7c_diff_loss` | 289 | 259 | 0.089396 |

---

## Main Findings

1. No Round 7 variant exceeded the current best `APT-MultiScaleDenseDecoder-P4` on overall test RMSE.
2. No Round 7 variant improved the anchor on both validation RMSE and validation RMSE@t+10, so 3-seed expansion was not triggered.
3. The best validation-score variant was:
   - `r7a_ssm_s32_e1`
   - but it still underperformed the anchor on test RMSE and long-horizon test error
4. The only variant that slightly improved test `RMSE@t+10` was:
   - `r7a_ssm_s16_e1`
   - `1.7817` vs anchor `1.7836`
   - however, its overall RMSE was still worse: `1.6224` vs `1.5999`
5. Tail refinement did not help in the current setup.
6. Differential loss did not produce a net gain over the plain SSM branch.

---

## Go / No-Go Decision

Round 7 does **not** trigger 3-seed verification.

Reason:

- the best Round 7 candidate did not beat the current anchor on the required validation criteria
- overall test RMSE also remained worse than the current best APT model

Therefore the best APT line still remains:

- `APT-MultiScaleDenseDecoder-P4`

---

## Conclusion

Round 7 suggests that replacing the temporal TCN branch with the current lightweight SSM branch is not enough to beat the existing best APT line.

Most useful takeaway:

- `SSM state = 16, expand = 1` showed a very small positive signal on `RMSE@t+10`, but not enough to justify promotion

At this point, the cleanest paper-facing position is unchanged:

- keep `APT-MultiScaleDenseDecoder-P4` as the final best APT variant
- treat Round 7 as a negative-but-informative follow-up showing that a direct temporal-branch swap did not outperform the multi-scale decoder anchor
