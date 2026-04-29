# Round 10-A.1: Heterogeneity-Aware 2-Expert Decoder

## Goal

Round 10-A.1 tests a minimal heterogeneity-aware decoder expert design on top of the current nationwide APT mainline:

- shared nationwide backbone unchanged
- decoder-only experts
- soft routing
- 2 experts
- single-seed screen (`20260407`)

The design keeps the main method family intact:

- `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- Ireland-wide harmonized joint training
- `U` only
- 6-channel input with `time_mask`

## Configuration

Experiment directory:

- `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_round10\apt_multiscale_hed2_p4_ireland_u_6ch`

Model:

- `APT-HED-2Expert-P4-Ireland-U-6ch`

Initialization:

- warm-start from nationwide joint anchor:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth`

Trainable parameters:

- only router / heterogeneity descriptor / decoder experts
- `239,044 / 14,085,720`
- `1.70%` of total parameters

Training:

- batch size `16`
- max epochs `100`
- learning rate `2e-4`
- scheduler `warmup + cosine`
- patience `20`

Routing condition:

- tile embedding
- history `time_mask` mean / std / tail mean
- history `disp` mean / std

Regularization:

- expert balance weight `0.05`
- entropy weight `0.01`

## Training outcome

- normal early-stopped run
- best epoch `6`
- stopped at epoch `26`
- best validation loss `0.062673`

## Test metrics

| Variant | Test RMSE | Test MAE | Test R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: |
| Nationwide joint anchor | 1.565337 | 1.022135 | 0.926408 | 1.737347 |
| Round 10-A.1 (`APT-HED-2Expert`) | 1.566789 | 1.022416 | 0.926271 | 1.738972 |

## Interpretation

- This first 2-expert decoder-only version is **very close** to the nationwide joint anchor.
- However, it does **not** produce a net improvement on:
  - overall RMSE
  - MAE
  - R2
  - long-horizon RMSE

So as a single-seed quick screen, Round 10-A.1 is a **near-tie but not a win**.

## Router utilization diagnostic

Validation-set routing statistics from the best checkpoint:

- mean expert weights:
  - expert 1: `0.499431`
  - expert 2: `0.500569`
- std across validation batches:
  - expert 1: `3.21e-06`
  - expert 2: `3.21e-06`

This is the most important diagnostic from Round 10-A.1:

- the router did **not** collapse to a single expert
- but it also did **not** learn meaningful specialization
- instead, it stayed almost perfectly uniform at `50 / 50`

That suggests the current limitation is not instability, but weak expert differentiation.

## Practical takeaway

Round 10-A.1 does **not** justify a 3-seed expansion yet.

If this line is continued later, the next rational upgrades are:

1. richer routing inputs
   - add centroid / coordinate embedding
   - add stronger history descriptors
2. weaker entropy encouragement later in training
   - or temperature annealing for sharper routing
3. slightly deeper expert tails
   - while still keeping encoder frozen

At the current state, the nationwide main single model remains:

- `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`

and the strongest score-pushing result remains the ensemble / soup line from Round 9.5 follow-up.
