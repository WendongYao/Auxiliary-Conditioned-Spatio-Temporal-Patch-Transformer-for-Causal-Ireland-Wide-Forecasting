# Ireland-wide Round 11-A: Ortho Vertical (`U`) + East-West (`E`) Multitask APT

## Goal

Evaluate whether adding the Ortho East-West component `E` helps the current Ireland-wide APT mainline under a clean three-way comparison:

- reference: nationwide `U-only` anchor
- control: `U+E` input, but still predict `U` only
- multitask: `U+E` input with shared backbone and dual heads (`U` main, `E` auxiliary)

The `U` component remains the primary task and the primary evaluation target.

## Data / Setting

- product type: EGMS Ortho
- target component: `U` = Ortho Vertical
- auxiliary component: `E` = Ortho East-West
- dataset root: `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_ue_joint_e32n34`
- dataset variant: `joint_7ch_ue`
- input channels:
  - `disp_u`
  - `velocity_u`
  - `acceleration_u`
  - `disp_e`
  - `day_sin`
  - `day_cos`
  - `time_mask`

## Important Training Note

This round was run as a **single-seed quick screen**.

Both new Round 11 models were launched with the normal training recipe, but the long training jobs exceeded the tool runtime window before natural early stopping. For fairness, both variants were evaluated from their saved `best_model.pth` checkpoints:

- `UE-input / U-only`: best checkpoint at epoch `37`
- `UE-input / dual-head multitask`: best checkpoint at epoch `63`

So these are valid best-checkpoint evaluations, but they are **not** full naturally finished runs.

## Comparison Table

| Variant | Best epoch | Best val loss | Test RMSE | Test MAE | Test R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nationwide anchor `U-only` | 61 | 0.069340 | 1.565337 | 1.022135 | 0.926408 | 1.737347 |
| `U+E` input, `U-only` head | 37 | 0.069259 | 1.575222 | 1.026355 | 0.925475 | 1.746258 |
| `U+E` input, dual-head multitask (`L = L_U + 0.2 L_E`) | 63 | 0.106215 | 1.582302 | 1.032830 | 0.924804 | 1.740968 |

## Interpretation

This round gives a fairly clean answer:

- adding `E` as an extra input channel **did not** improve the nationwide `U` anchor
- adding multitask `E` supervision **also did not** recover that gap
- the multitask model slightly improved over the `U+E` input-only control on long-horizon error:
  - `1.740968` vs `1.746258`
- but it still remained worse than the current nationwide anchor:
  - overall RMSE: `1.582302` vs `1.565337`
  - RMSE@t+10: `1.740968` vs `1.737347`

So the current evidence says:

- `E` is **not** giving a useful boost in this minimal 7-channel setup
- the mainline should remain the nationwide `U-only` anchor
- Round 11-A is a negative result for now

## Decision

- keep the single-model mainline as:
  - `apt_multiscale_decoder_p4_ireland_u_6ch`
- do **not** expand the current Round 11-A variants to 3 seeds
- if this line is revisited later, the next logical follow-up is:
  - full naturally finished training runs
  - a stronger `U+E` input version with `vel_e` and `acc_e`
  - or a cleaner fairness control for strongest baselines under the same `U+E` input
