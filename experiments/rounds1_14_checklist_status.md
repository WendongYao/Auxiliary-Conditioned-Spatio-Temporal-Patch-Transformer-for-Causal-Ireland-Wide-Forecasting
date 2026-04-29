# Checklist Comparison Against Final Closure Package

This file compares the final closure package against `C:\Users\Jupyter\Desktop\checklist.md`.

## A. Must-have

- [x] Freeze the single-model mainline as `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- [x] Freeze the strongest baseline as `AC-STGCN`
- [x] Freeze the best enhancement layer and keep it separate from the mainline
- [x] Add `anchor vs no time_mask`
- [x] Add `anchor vs no tile embedding`
- [x] Build the main result table
- [x] Add the fairness-check section
- [x] Keep the required main-text figures:
  - [x] horizon-wise RMSE
  - [x] qualitative figure with two cases
  - [x] core ablation figure
- [x] Add a methods/experiments draft that rewrites the protocol and experiment story

## B. Nice-to-have

- [ ] `3-seed anchor`
- [ ] `3-seed best enhancement`
- [x] per-sample win rate
- [x] compute/deployment cost table
- [x] protocol schematic
- [x] figure split into main-text vs appendix groups

## C. Appendix-only

- [x] negative/near-negative branch archive retained
- [x] negative branch summary figure kept for appendix use
- [x] enhancement details kept separate from the mainline
- [x] reproducibility package description added

## Remaining open items

Only the two multi-seed stability reruns remain open, and both are optional rather than blockers for the final write-up:

1. `3-seed anchor`
2. `3-seed best enhancement`

Everything else from the checklist is now either implemented in the final closure package or intentionally archived as appendix material.
