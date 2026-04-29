# Ireland-Wide Multi-Tile U-Component Experiments

## Scope

- Product line: EGMS Ortho
- Country coverage: Ireland-wide multi-tile
- Component used: `U` only
- Target tile for downstream evaluation: `E32N34`
- Shared model: `APT-MultiScaleDenseDecoder-P4`
- Input channels:
  - `disp`
  - `velocity`
  - `acceleration`
  - `day_sin`
  - `day_cos`
  - `time_mask`

## Processed Dataset

- Processed root:
  - `C:\Users\Jupyter\Desktop\TAES2026\data\processed\ireland_multitile_u_joint_e32n34`
- Number of extracted Ireland Ortho U tiles: `18`
- Joint-train samples across all tiles: `3996`
- Target-tile (`E32N34`) train / val / test samples:
  - train: `222`
  - val: `11`
  - test: `12`

## Experiments

### 1. Single-tile reference

- Experiment:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_round5_screen\seed_20260407\apt_multiscale_decoder_p4_5ch`
- Test RMSE: `1.5999`
- Test RMSE@t+10: `1.7836`

### 2. Ireland-wide joint training

- Experiment:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch`
- Test RMSE: `1.5653`
- Test MAE: `1.0221`
- Test R^2: `0.9264`
- Test RMSE@t+1: `1.2105`
- Test RMSE@t+10: `1.7373`

### 3. Ireland-wide pretrain + target fine-tune (`lr=5e-5`)

- Experiment:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_finetune\apt_multiscale_decoder_p4_ireland_u_6ch`
- Init checkpoint:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth`
- Test RMSE: `1.5687`
- Test RMSE@t+10: `1.7328`

### 4. Ireland-wide pretrain + target fine-tune (`lr=2e-5`)

- Experiment:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_finetune_lr2e5\apt_multiscale_decoder_p4_ireland_u_6ch`
- Init checkpoint:
  - `C:\Users\Jupyter\Desktop\TAES2026\experiments_multitile_joint\apt_multiscale_decoder_p4_ireland_u_6ch\best_model.pth`
- Test RMSE: `1.5665`
- Test RMSE@t+10: `1.7291`

## Takeaways

- Ireland-wide joint training is a clear improvement over the previous single-tile best model.
- Fine-tuning on the target tile improves long-horizon error slightly, but does not beat joint-only training on overall RMSE in the current runs.
- Current best multitile result is still the joint-training model.
