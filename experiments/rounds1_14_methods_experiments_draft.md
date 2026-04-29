# Rounds 1-14 Paper Draft: Methods and Experiments

## Methods draft

### Problem setting

We formulate the task as causal forecasting over harmonized EGMS Ortho `U` (vertical) displacement maps. For each forecast origin, the model receives a historical window of length `T_in` and predicts the next `T_out` displacement maps. All experiments follow chronological splitting, train-only normalization, and no cross-boundary window construction.

### Harmonized Ireland-wide multi-tile protocol

The main protocol extends forecasting from a single tile to a harmonized Ireland-wide multi-tile regime. Each tile remains an independent sample source, while all tiles share one model parameterization. We do **not** build a national mosaic. Instead, training batches mix samples from multiple tiles under a shared backbone. This preserves causal window construction and avoids seam-related artifacts while letting the model learn cross-tile regularities under a common EGMS Ortho reference frame.

### Input representation

The final single-model mainline uses six causal input channels:

1. displacement
2. velocity
3. acceleration
4. `day_sin`
5. `day_cos`
6. `time_mask`

The `time_mask` channel explicitly marks temporal availability under the harmonized timeline. In the nationwide setting we also add a learned tile embedding so that the shared model can condition on region identity/domain shift without abandoning shared training.

### Model

The main model is `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`. The backbone follows the APT family, and the decoder uses the multi-scale dense reconstruction head that emerged as the strongest architectural component during the earlier rounds. The mainline paper claim should therefore be framed as:

- APT with multi-scale dense decoding
- under a harmonized Ireland-wide causal forecasting protocol
- with `time_mask` and tile embedding retained as meaningful design components

### Causal descriptors

Velocity and acceleration are always estimated causally from the historical portion of each forecast sample. No descriptors are computed using future observations. This keeps descriptor construction aligned with the deployment-time information set.

### Normalization and leakage control

All normalization statistics are fitted on the training pool only. Validation and test samples reuse the fitted training statistics without refitting. The same rule applies to later static and dynamic augmentation branches: all preprocessing that requires fitting is performed after the split, never before.

## Experiments draft

### Evaluation protocol

The target evaluation tile remains `E32N34`, with its validation/test split fixed throughout the nationwide phase. This means later branches are compared against a stable target-tile evaluation rather than silently changing the test regime.

### Main comparisons

The final experimental story should be organized around four comparison layers:

1. single-tile best APT
2. Ireland-wide harmonized anchor
3. strongest baseline (`AC-STGCN`)
4. best engineering enhancement (prediction ensemble or soup)

This structure makes the major step change clear: the strongest gain comes from moving from single-tile forecasting to harmonized Ireland-wide training, not from late-stage architecture churn.

### Fairness statement

The strongest baseline fairness requirement is already satisfied at the minimum necessary level. The nationwide `AC-STGCN` run uses dataset variant `joint_6ch_time_mask`, so the baseline already sees the harmonized six-channel input including `time_mask`. We do not add a tile-embedding analogue to the baseline because that would cross the line from fairness adjustment into redesigning the baseline itself.

### Key design ablations

The two most important design ablations are:

1. anchor vs `no time_mask`
2. anchor vs `no tile embedding`

These directly test whether the mainline gain is caused by meaningful nationwide design components or merely by implementation detail. Both ablations are below the anchor on overall RMSE and long-horizon RMSE, which supports keeping both components in the final method.

### Enhancement layer

The best engineering enhancement is the pairwise prediction ensemble of `joint_anchor + finetune_lr2e5`. However, it should be presented as an optional enhancement layer rather than a replacement for the mainline because:

- it requires two completed training trajectories
- it doubles inference passes
- the strongest single-model story remains the anchor

If a single-checkpoint enhancement is needed, the pairwise soup is the cleaner deployment-friendly alternative.

### Negative and near-negative branches

The final paper should explicitly preserve the negative/near-negative branches rather than hiding them. These include:

- decoder experts / HED
- test-time adaptation
- masked pretraining variants
- `U+E` multitask
- UK+Ireland cross-country expansion
- static exogenous branches
- precipitation-only dynamic pilot

The value of this archive is that it bounds the method: it shows that the final mainline was not selected from a narrow or fragile search path.

## Suggested main-text structure

### Main text

1. protocol and harmonized nationwide setting
2. mainline model
3. main result table
4. horizon-wise comparison figure
5. key design ablation figure/table
6. qualitative figure with two cases
7. short fairness paragraph

### Appendix / supplementary

1. negative-branch summary figure
2. branch archive table
3. enhancement details
4. reproducibility package description
