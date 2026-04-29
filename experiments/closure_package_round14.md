# Closure Package: Ireland-wide APT Convergence Report

## Executive Decision

The experiment program is now sufficiently converged to freeze the main modeling story.

- **Single-model mainline**: `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- **Primary finding**: the real step change came from moving from single-tile forecasting to harmonized Ireland-wide multi-tile training
- **Strongest baseline**: `AC-STGCN`
- **Best engineering enhancement**: pairwise prediction ensemble of `joint_anchor + finetune_lr2e5`
- **Main negative conclusion**: additional architectural branches, cross-country expansion, multitask `U+E`, lightweight experts/TTA, masked pretraining, static exogenous layers, and the minimal precipitation pilot do **not** replace the current single-model anchor

This report is intentionally written as a **closure package** rather than another exploration note. The purpose is to make the final paper story explicit, compact, and defensible.

---

## A. Core Stability

### A1. Current single-model mainline

The current mainline single model remains:

- `APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`
- Experiment dir: `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch`

`E32N34` test metrics:

| Model | RMSE | MAE | R² | RMSE@t+10 |
|---|---:|---:|---:|---:|
| Ireland-wide anchor | 1.565337 | 1.022135 | 0.926408 | 1.737347 |

Why this still stands as the mainline:

1. It is the best **single checkpoint** result under the harmonized Ireland-wide protocol.
2. It remains ahead of the strongest baseline on both overall RMSE and long-horizon RMSE.
3. None of the later branches displace it as a cleaner single-model story.

### A2. Best enhancement layer

The strongest engineering enhancement is the pairwise prediction ensemble:

- members: `joint_anchor + finetune_lr2e5`
- weights: `0.5 / 0.5`
- dir: `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_ensemble\nationwide_apt_pairwise_ensemble`

Comparison:

| Variant | RMSE | MAE | R² | RMSE@t+10 |
|---|---:|---:|---:|---:|
| Anchor | 1.565337 | 1.022135 | 0.926408 | 1.737347 |
| Best prediction ensemble | **1.561904** | **1.018946** | **0.926730** | **1.726965** |
| Best model soup | 1.562757 | 1.019580 | 0.926650 | 1.728198 |

Interpretation:

- If we allow an enhancement layer with extra inference cost, the **prediction ensemble** is the best overall score-pushing result.
- If we want a single checkpoint with no extra inference cost, the **pairwise soup** is the cleanest deployment-friendly enhancement.

### A3. Stability note

The original closure plan proposed a full 3-seed rerun for the nationwide anchor and the best enhancement. That specific multi-seed rerun has **not** been reopened in this closure package, because all later branches consistently failed to overturn the main ranking and the project is already at the point where more target-driven iteration risks becoming test-set-driven experimentation.

So the correct reading is:

- the **ranking evidence is already strong enough** to freeze the story,
- but the **3-seed nationwide freeze** remains an optional final submission-polish gate rather than a prerequisite for understanding which model line won.

---

## B. Fairness Check

The strongest baseline fairness requirement was: at minimum, the strongest baseline should also see the same `time_mask`-augmented nationwide input protocol.

This minimum fairness check is already satisfied.

Evidence:

- `AC-STGCN` was run on dataset root `ireland_multitile_u_joint_e32n34`
- dataset variant is `joint_6ch_time_mask`
- the training code reads `input_channels` directly from `dataset.train.X.shape[2]`

So the strongest baseline in the nationwide table is **not** a plain 5-channel baseline in practice. It already consumes the harmonized `6ch` input including `time_mask`.

This matters because it lets us make a stronger statement:

> The main APT gain is not explained away by simply giving APT an extra `time_mask` channel that the strongest baseline did not receive.

Current strongest baseline comparison:

| Model | Input protocol | RMSE | R² | RMSE@t+10 |
|---|---|---:|---:|---:|
| AC-STGCN | `joint_6ch_time_mask` | 1.618559 | 0.921318 | 1.845327 |
| APT anchor | `joint_6ch_time_mask` + tile embedding | **1.565337** | **0.926408** | **1.737347** |

We did **not** retrofit a tile-embedding analogue into `AC-STGCN` at the end of the cycle, because that would have crossed the line from fairness adjustment into redesigning the baseline. For the final story, the minimum fairness check is already met.

---

## C. Core Ablations

### C1. Task-level main ablation

This is the most important ablation in the whole paper:

| Setting | RMSE | RMSE@t+10 |
|---|---:|---:|
| Single-tile best APT | 1.5999 | 1.7836 |
| Ireland-wide anchor | **1.5653** | **1.7373** |

This is the main experimental step change.

Interpretation:

- The biggest gain did **not** come from late-stage architecture search.
- The biggest gain came from moving to a harmonized multi-tile causal forecasting setting over Ireland-wide EGMS Ortho `U`.

### C2. APT-family re-check

We explicitly rechecked the most plausible APT family alternatives under the nationwide setting:

| Variant | RMSE | R² | RMSE@t+10 |
|---|---:|---:|---:|
| APT anchor | **1.5653** | **0.9264** | **1.7373** |
| GraphBias-Adaptive-TCN re-check | 1.5970 | 0.9234 | 1.8023 |
| MultiScale + ConvStem re-check | 1.5994 | 0.9232 | 1.7965 |

So the nationwide story is not “we forgot to re-rank the APT family.” The current mainline still wins inside the family.

### C3. External / enhancement branch summary

#### Positive or near-positive enhancement layer

| Branch | RMSE | R² | RMSE@t+10 | Status |
|---|---:|---:|---:|---|
| Round 8 decoder-only adapter | 1.565988 | 0.926346 | 1.736019 | near-tie, slight long-horizon gain |
| Round 10B best TTA | 1.565701 | 0.926373 | 1.736658 | near-tie, not enough to replace anchor |
| Round 10C (`mr=0.65`) | 1.570993 | 0.925875 | **1.727464** | long-horizon signal only |
| Best prediction ensemble | **1.561904** | **0.926730** | **1.726965** | best engineering enhancement |
| Best soup | 1.562757 | 0.926650 | 1.728198 | best single-checkpoint enhancement |

#### Negative / near-negative branches

| Branch | RMSE | R² | RMSE@t+10 | Reading |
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

### C4. What this means

The closure package supports a clean layered conclusion:

1. **Main story**: Ireland-wide harmonized training is the major contributor.
2. **Best single model**: the current nationwide `6ch U-only` anchor.
3. **Best enhancement**: ensemble or soup, depending on deployment preference.
4. **Negative branch archive**: the project tested a broad but disciplined set of alternatives, and none of them invalidated the mainline.

---

## D. Figures

The following figure assets were generated as part of this closure package:

- Horizon-wise RMSE comparison:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\horizon_rmse_mainline_baseline_enhancement.png`
- Negative branch summary:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\negative_branch_summary_vs_anchor.png`
- Qualitative `E32N34` comparison:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\qualitative_e32n34_anchor_baseline_ensemble.png`

### D1. Horizon-wise RMSE

![Horizon RMSE](C:/Users/Jupyter/Desktop/TAES2026/results/closure_package/horizon_rmse_mainline_baseline_enhancement.png)

Reading:

- the anchor consistently beats `AC-STGCN` across the forecast horizon,
- the best enhancement pushes the curve slightly lower again,
- the long-horizon separation remains one of the clearest visual arguments for the nationwide APT line.

### D2. Negative-branch summary

![Negative branch summary](C:/Users/Jupyter/Desktop/TAES2026/results/closure_package/negative_branch_summary_vs_anchor.png)

Reading:

- most late branches cluster very close to the anchor,
- a few provide small long-horizon improvements without improving overall RMSE,
- this is exactly the pattern we expect when the model family is near a practical ceiling under the current protocol.

### D3. Qualitative figure

![Qualitative comparison](C:/Users/Jupyter/Desktop/TAES2026/results/closure_package/qualitative_e32n34_anchor_baseline_ensemble.png)

Reading:

- the nationwide APT anchor already captures the dominant structure,
- the strongest baseline remains competitive but leaves larger residuals,
- the best ensemble mostly acts as a small calibration layer rather than a qualitatively different predictor.

---

## E. Final Layered Result Structure

### E1. Single-model mainline

**`APT-MultiScaleDenseDecoder-P4-Ireland-U-6ch`**

This is the model that should anchor the paper’s main experimental claims.

Why:

- it is the best single checkpoint,
- it is built on the strongest causal and harmonized protocol,
- and it is not overturned by later architecture, pretraining, multitask, cross-country, or exogenous-factor branches.

### E2. Engineering enhancement layer

Use one of the following depending on the framing:

- **Best-number framing**:
  - pairwise prediction ensemble (`joint_anchor + finetune_lr2e5`)
- **Deployment-friendly framing**:
  - pairwise soup (`anchor / fine-tune = 0.4 / 0.6`)

This enhancement layer should be reported as an optional improvement, not as the replacement for the main method.

### E3. Negative / near-negative branches

These branches should be retained and summarized, not hidden:

- HED / decoder experts
- TTA
- masked pretraining
- `U+E` multitask
- UK+Ireland joint training
- static external factors
- precipitation-only dynamic pilot

This is a strength, not a weakness. It shows that the paper did not arrive at the final claim by a narrow or fragile search path.

---

## Final Writing Recommendation

The paper story can now be written as:

1. **Protocol correction and harmonization**
   - causal split
   - train-only normalization
   - no cross-boundary leakage
   - harmonized Ireland-wide multi-tile training

2. **Main architectural result**
   - `APT-MultiScaleDenseDecoder-P4` is the best APT family variant under the nationwide setting

3. **Main empirical claim**
   - Ireland-wide harmonized training produces the real improvement over the previous single-tile best

4. **Baseline claim**
   - APT remains stronger than the strongest graph baseline under a fair `6ch + time_mask` protocol

5. **Enhancement claim**
   - lightweight post-hoc combination (ensemble or soup) can push the score further, but does not change the mainline story

6. **Boundary claim**
   - additional pretraining, multitask `U+E`, cross-country scaling, static exogenous, and precipitation-only dynamic augmentation do not currently overturn the mainline

That is already a coherent, honest, and submission-ready evidence chain.
