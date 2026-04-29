# Auxiliary-Conditioned Spatio-Temporal Patch Transformer for Causal Ireland-Wide Forecasting

This repository contains the code and supplementary result artifacts needed to support the experiment, ablation, and appendix materials for the causal Ireland-wide forecasting study.

## Included in this upload

- `baseline_TASE/`
  - core training, registry, dataset-loading, and model code used by the released benchmark, ablations, and supplementary reruns
- `training_scripts/`
  - dataset builders, evaluation helpers, external-validation summarization, figure-generation scripts, and the support-masked sensitivity-check script
- `evaluation/`
  - lightweight evaluation utilities kept with the released workspace
- `results/closure_package/`
  - appendix-facing summary tables, figures, and the support-masked sensitivity-check outputs
- `experiments_external_phase1/summary/`
  - supplementary external-validation tables and reports, including:
    - `target_screening.csv`
    - `phase1_results_full.csv`
    - `phase1_deltas.csv`
    - `phase1_compact_table.csv`
    - `phase1_results.md`
- `experiments/`
  - compact markdown experiment logs and closure reports referenced by the appendix narrative

## Not included

The upload intentionally excludes:

- raw data
- processed training datasets
- large experiment checkpoints (`.pth`)
- large prediction dumps outside the appendix-facing summaries

This keeps the repository focused on reproducible code paths and compact result records rather than on bulky runtime artifacts.

## Sensitivity-check artifact

The supplementary support-masked sensitivity check requested during appendix revision is archived in:

- `results/closure_package/support_masked_metrics.csv`
- `results/closure_package/support_masked_metrics.json`
- `results/closure_package/support_masked_metrics.md`

These files recompute the test metrics on the same saved predictions but only over cells with positive rasterized observation support.
