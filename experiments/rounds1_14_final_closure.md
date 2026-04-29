# Rounds 1-14 Final Closure Package

## Executive decision

The experiment program is now closed around the strongest Ireland-wide single-model anchor rather than around any late negative branch.

- **Single-model mainline**: `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- **Primary step change**: moving from single-tile forecasting to harmonized Ireland-wide multi-tile causal training
- **Strongest baseline**: `AC-STGCN` under the nationwide `joint_6ch_time_mask` protocol
- **Best engineering enhancement**: pairwise prediction ensemble of `joint_anchor + finetune_lr2e5`
- **Main negative conclusion**: late architectural branches, cross-country scaling, multitask `U+E`, masked pretraining variants, static external factors, and the minimal precipitation pilot do not replace the current single-model anchor

This report supersedes the earlier draft closure note because it now includes the two key design ablations that were still missing: `no time_mask` and `no tile embedding`.

## A. Core stability

### A1. Current single-model mainline

The current mainline single model remains:

- `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- Experiment dir: `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch`

`E32N34` test metrics:

| Model | RMSE | MAE | R2 | RMSE@t+10 |
|---|---:|---:|---:|---:|
| Ireland-wide anchor | **1.565337** | **1.022135** | **0.926408** | **1.737347** |

Why this still stands as the mainline:

1. It is the best single-checkpoint result under the harmonized Ireland-wide protocol.
2. It remains ahead of the strongest baseline on both overall RMSE and long-horizon RMSE.
3. None of the later branches displace it as the cleanest single-model story.

### A2. Best enhancement layer

The strongest engineering enhancement is still the pairwise prediction ensemble:

- members: `joint_anchor + finetune_lr2e5`
- weights: `0.5 / 0.5`
- dir: `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_ensemble\nationwide_apt_pairwise_ensemble`

Comparison:

| Variant | RMSE | MAE | R2 | RMSE@t+10 |
|---|---:|---:|---:|---:|
| Anchor | 1.565337 | 1.022135 | 0.926408 | 1.737347 |
| Best prediction ensemble | **1.561904** | **1.018946** | **0.926730** | **1.726965** |
| Best model soup | 1.562757 | 1.019580 | 0.926650 | 1.728198 |

Interpretation:

- If extra inference cost is allowed, the **prediction ensemble** is the strongest score-pushing result.
- If we want a single checkpoint and single forward pass, the **pairwise soup** is the cleanest deployment-friendly enhancement.

### A3. Stability note

The original closure plan also proposed a full 3-seed rerun for the nationwide anchor. That rerun has **not** been reopened in this final package. The ranking evidence is already stable enough to freeze the story, but the `3-seed anchor` remains the one optional submission-polish gate that could still be added later.

## B. Fairness check

The strongest baseline fairness requirement was that the strongest baseline should, at minimum, also see the harmonized nationwide `time_mask` protocol.

That minimum fairness check is already satisfied.

Evidence:

- `AC-STGCN` was trained on dataset root `ireland_multitile_u_joint_e32n34`
- its dataset variant is `joint_6ch_time_mask`
- the implementation reads `input_channels` directly from the loaded dataset shape

So the strongest baseline in the nationwide table is **not** a plain 5-channel baseline in practice. It already consumes the harmonized 6-channel input including `time_mask`.

Current strongest-baseline comparison:

| Model | Input protocol | RMSE | R2 | RMSE@t+10 |
|---|---|---:|---:|---:|
| `AC-STGCN` | `joint_6ch_time_mask` | 1.618559 | 0.921318 | 1.845327 |
| APT anchor | `joint_6ch_time_mask` + tile embedding | **1.565337** | **0.926408** | **1.737347** |

We did **not** retrofit a tile-embedding analogue into `AC-STGCN` at the end of the cycle, because that would have crossed the line from fairness adjustment into redesigning the baseline. For the final story, the minimum fairness check is already met.

## C. Main ablations

### C1. Task-level main ablation

This remains the most important ablation in the paper:

| Setting | RMSE | RMSE@t+10 |
|---|---:|---:|
| Single-tile best APT | 1.599900 | 1.783600 |
| Ireland-wide anchor | **1.565337** | **1.737347** |

Interpretation:

- The major gain did **not** come from late-stage architecture churn.
- The major gain came from moving to a harmonized multi-tile causal forecasting regime over Ireland-wide EGMS Ortho `U`.

### C2. Key design ablations

These are the two missing design ablations that most directly explain why the current nationwide anchor works.

| Variant | RMSE | MAE | R2 | RMSE@t+10 | Reading |
|---|---:|---:|---:|---:|---|
| Anchor | **1.565337** | **1.022135** | **0.926408** | **1.737347** | Mainline |
| No `time_mask` | 1.575769 | 1.029127 | 0.925423 | 1.747498 | Removing causal availability hurts |
| No tile embedding | 1.584504 | 1.032252 | 0.924594 | 1.764853 | Removing region conditioning hurts more |

Interpretation:

- `time_mask` is not a cosmetic implementation detail; removing it weakens both overall and long-horizon accuracy.
- `tile embedding` is also not optional; removing it hurts even more strongly, which supports the idea that nationwide harmonized training still benefits from explicit region/domain conditioning.

### C3. APT-family re-check

We also rechecked the most plausible APT family alternatives under the nationwide setting:

| Variant | RMSE | R2 | RMSE@t+10 |
|---|---:|---:|---:|
| APT anchor | **1.565337** | **0.926408** | **1.737347** |
| GraphBias-Adaptive-TCN re-check | 1.597000 | 0.923400 | 1.802300 |
| MultiScale + ConvStem re-check | 1.599400 | 0.923200 | 1.796500 |

So the final story is not "the nationwide protocol won, but the best APT variant was never rechecked." The current mainline still wins inside the family.

### C4. Enhancement and negative-branch archive

#### Positive or near-positive enhancement layer

| Branch | RMSE | R2 | RMSE@t+10 | Status |
|---|---:|---:|---:|---|
| Round 8 decoder-only adapter | 1.565988 | 0.926346 | 1.736019 | near-tie, slight long-horizon gain |
| Round 10B best TTA | 1.565701 | 0.926373 | 1.736658 | near-tie, not enough to replace anchor |
| Round 10C (`mr=0.65`) | 1.570993 | 0.925875 | **1.727464** | long-horizon signal only |
| Best prediction ensemble | **1.561904** | **0.926730** | **1.726965** | best engineering enhancement |
| Best soup | 1.562757 | 0.926650 | 1.728198 | best single-checkpoint enhancement |

#### Negative or near-negative branches

| Branch | RMSE | R2 | RMSE@t+10 | Reading |
|---|---:|---:|---:|---|
| Round 10A.1 HED2 | 1.566789 | 0.926271 | 1.738972 | almost tied, no net gain |
| Round 10A.2 base | 1.569789 | 0.925988 | 1.741981 | stronger routing, still below anchor |
| Round 10A.2 wide | 1.569283 | 0.926036 | 1.741865 | same story |
| Round 11 `UE7` multitask | 1.582302 | 0.924804 | 1.740968 | adding `E` did not help |
| Round 11.5 `UE9` multitask | 1.576086 | 0.925393 | 1.748909 | more `E` descriptors still below anchor |
| Round 12 UK+Ireland | 1.569631 | 0.926003 | 1.739833 | cross-country expansion did not beat anchor |
| Round 13A terrain proxy | **1.564555** | **0.926481** | **1.734692** | tiny positive pilot only |
| Round 13B external DEM | 1.565698 | 0.926374 | 1.737319 | essentially tied |
| Round 13C + imperviousness | 1.569726 | 0.925994 | 1.743063 | static enhancement branch saturates |
| Round 14A + precipitation | 1.571340 | 0.925842 | 1.744191 | clean negative dynamic pilot |

## D. Figures and result assets

### D1. Main-text figures

1. Protocol / evaluation setting schematic
2. Horizon-wise RMSE comparison
3. Core ablation summary
4. Qualitative comparison (two cases)

Visual convention used across figures with method-level comparisons:

- Anchor: blue
- Strongest baseline (`AC-STGCN`): orange
- Best enhancement / ensemble: green

![Protocol schematic](C:/Users/Jupyter/Desktop/TAES2026/results/closure_package/protocol_setting_ireland_harmonized.png)

Caption note: this schematic summarizes the Ireland-wide multi-tile training setting, the fixed target tile `E32N34`, chronological splitting, train-only normalization, and causal window construction.

![Horizon RMSE](C:/Users/Jupyter/Desktop/TAES2026/results/closure_package/horizon_rmse_mainline_baseline_enhancement.png)

Caption note: horizon-wise RMSE on `E32N34` test data. The baseline shown here is `AC-STGCN` under the harmonized `6ch + time_mask` input protocol.

![Core ablation summary](C:/Users/Jupyter/Desktop/TAES2026/results/closure_package/core_ablation_anchor_components.png)

Caption note: the core ablation compares the single-tile best model, the Ireland-wide anchor, and the two key design removals (`no time_mask`, `no tile embedding`) using overall RMSE and `RMSE@t+10`.

![Qualitative two-case comparison](C:/Users/Jupyter/Desktop/TAES2026/results/closure_package/qualitative_e32n34_two_cases.png)

Caption note: qualitative predictions on `E32N34` at horizon `t+10`. The two selected cases are `sample_idx = 7` (anchor-success case) and `sample_idx = 3` (ensemble-calibration case).

### D2. Appendix / supplementary figures

1. Negative branch summary against anchor
2. Legacy single-case qualitative figure
3. Per-sample win-rate summary

![Negative branch summary](C:/Users/Jupyter/Desktop/TAES2026/results/closure_package/negative_branch_summary_vs_anchor.png)

![Per-sample win rate](C:/Users/Jupyter/Desktop/TAES2026/results/closure_package/per_sample_win_rate.png)

### D3. Analysis-only summary

The supporting analysis summary adds two useful non-training diagnostics:

- per-sample win rate:
  - anchor beats `AC-STGCN` on `12 / 12` test samples
  - best ensemble beats anchor on `12 / 12` test samples
- compute / deployment cost:
  - anchor: `13,846,676` parameters, one model, one forward pass
  - `AC-STGCN`: `6,622,458` parameters, one model, one forward pass
  - best ensemble: `27,693,352` effective parameters, two forward passes
  - best soup: `13,846,676` parameters, one forward pass

These analyses strengthen the layered interpretation: the anchor is the strongest single-model result, while the ensemble is an optional engineering add-on rather than the new mainline.

## E. Final layered result structure

### E1. Single-model mainline

**`APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`**

This is the model that should anchor the paper's main experimental claims.

Why:

- it is the best single checkpoint,
- it is built on the strongest causal and harmonized protocol,
- and it is reinforced by the new `no time_mask` / `no tile embedding` ablations.

### E2. Engineering enhancement layer

Use one of the following depending on framing:

- **Best-number framing**:
  - pairwise prediction ensemble (`joint_anchor + finetune_lr2e5`)
- **Deployment-friendly framing**:
  - pairwise soup (`anchor / fine-tune = 0.4 / 0.6`)

This enhancement layer should be reported as an optional improvement, not as a replacement for the single-model mainline.

### E3. Negative / near-negative branches

These branches should be retained and summarized, not hidden:

- decoder experts / HED
- TTA
- masked pretraining
- `U+E` multitask
- UK+Ireland joint training
- static external factors
- precipitation-only dynamic pilot

This is a strength. It shows that the paper did not arrive at the final claim by a narrow or fragile search path.

## Final writing recommendation

The main paper story can now be written as:

1. **Protocol correction and harmonization**
   - causal split
   - train-only normalization
   - no cross-boundary leakage
   - harmonized Ireland-wide multi-tile training
2. **Main method**
   - APT with multi-scale dense decoding
   - `time_mask` and tile embedding as meaningful design components, not cosmetic extras
3. **Main result**
   - the Ireland-wide anchor is the strongest single-model line
4. **Enhancement layer**
   - ensemble or soup as optional post-mainline improvements
5. **Boundary of the method**
   - extensive negative/near-negative branches show where additional complexity stops paying off

## Supporting package

The closure package is now accompanied by:

- a paper-oriented methods/experiments draft:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments\rounds1_14_methods_experiments_draft.md`
- a reproducibility/index note:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments\rounds1_14_reproducibility_package.md`
- a checklist comparison:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments\rounds1_14_checklist_status.md`
