# Rounds 1-14 Reproducibility Package

## Dataset roots and variants

### Main Ireland-wide dataset

- Root: `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_joint_e32n34`
- Mainline variant: `joint_6ch_time_mask`
- Closure ablation variant: `joint_5ch_no_time_mask`

### Static and dynamic augmentation datasets

- Round 13A terrain proxy:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_staticterrain_e32n34`
- Round 13B external DEM:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_externaldem_e32n34`
- Round 13C external DEM + imperviousness:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_externaldem_impervious_e32n34`
- Round 14A precipitation pilot:
  - dataset stays aligned with the Ireland-wide `U` anchor protocol while adding the precipitation-derived channel inside the round-specific experiment pipeline

### Other archived datasets

- `U+E` multitask:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_ue_joint_e32n34`
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_ue9_joint_e32n34`
- UK+Ireland expansion:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\uk_ireland_multitile_u_joint_e32n34`

## Primary checkpoints

### Single-model mainline

- Anchor:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth`

### Strongest baseline

- `AC-STGCN`:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_baselines\ac_stgcn_5ch\best_model.pth`

### Enhancement layer

- Fine-tune companion:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_finetune_lr2e5\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth`
- Best prediction ensemble assets:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_ensemble\nationwide_apt_pairwise_ensemble`
- Best soup assets:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_soup\nationwide_anchor_finetune_pairwise_soup`

### Key closure ablations

- No `time_mask`:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_closure_ablation\apt_multiscale_decoder_p4_ireland_u_5ch_notimemask\best_model.pth`
- No tile embedding:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_closure_ablation\apt_multiscale_decoder_p4_ireland_u_6ch_notileemb\best_model.pth`

## Figure assets

- Manifest:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\figure_manifest.md`
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\figure_manifest.json`
- Analysis summary:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\analysis_summary.md`
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\closure_analysis_summary.json`

## Scripts used in the closure package

### Dataset / preprocessing

- Closure ablation variants:
  - `C:\Users\Jupyter\Desktop\TAES2026\training_scripts\build_ireland_multitile_closure_ablation_variants.py`
- External DEM download:
  - `C:\Users\Jupyter\Desktop\TAES2026\training_scripts\download_copdem_earthengine.py`
- CLMS imperviousness download:
  - `C:\Users\Jupyter\Desktop\TAES2026\training_scripts\download_imperviousness_clms_wms.py`

### Training entry points

- Main training entry:
  - `C:\Users\Jupyter\Desktop\TAES2026\baseline_TASE\scripts\train_deep_model.py`
- Round 13B external DEM pipeline:
  - `C:\Users\Jupyter\Desktop\TAES2026\baseline_TASE\scripts\run_round13b_external_dem.py`
- Round 13C static imperviousness pipeline:
  - `C:\Users\Jupyter\Desktop\TAES2026\baseline_TASE\scripts\run_round13c_static_impervious.py`

### Enhancement / analysis scripts

- Ensemble:
  - `C:\Users\Jupyter\Desktop\TAES2026\baseline_TASE\scripts\run_multitile_prediction_ensemble.py`
- Soup:
  - `C:\Users\Jupyter\Desktop\TAES2026\baseline_TASE\scripts\run_multitile_model_soup.py`

## Branch archive index

### Positive or near-positive branches

- Round 8 decoder-only adapter
- Round 10B best TTA
- Round 10C `mr=0.65`
- Best prediction ensemble
- Best soup

### Negative or near-negative branches

- Round 10A.1 / 10A.2 HED
- Round 11 / 11.5 `U+E`
- Round 12 UK+Ireland
- Round 13A / 13B / 13C static exogenous
- Round 14A precipitation pilot

## Final note

The closure package is intentionally centered on the strongest anchor. Everything in this reproducibility note is therefore organized around:

1. the main Ireland-wide `6ch U-only` single-model checkpoint
2. the strongest baseline under the harmonized protocol
3. the best optional enhancement layer
4. the archived branches that define the method boundary
