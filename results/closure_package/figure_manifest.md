# Final Closure Figure Manifest

Main-text figures:

- Protocol / evaluation setting schematic:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\protocol_setting_ireland_harmonized.png`
  - caption focus: Ireland-wide multi-tile training, target tile `E32N34`, chronological split, train-only normalization, causal windows
- Horizon-wise RMSE comparison:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\horizon_rmse_mainline_baseline_enhancement.png`
  - caption focus: baseline is `AC-STGCN (6ch + time_mask)`
- Core ablation summary:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\core_ablation_anchor_components.png`
  - caption focus: single-tile best vs Ireland anchor vs `no time_mask` vs `no tile embedding`
- Core ablation zoomed view:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\core_ablation_anchor_components_zoom.png`
  - caption focus: zoomed y-axis for clearer separation among the anchor-centered ablations
- Qualitative comparison (two cases):
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\qualitative_e32n34_two_cases.png`
  - caption focus: `sample_idx = 7` and `sample_idx = 3`, both shown at horizon `t+10`

Appendix / supplementary figures:

- Negative branch summary against anchor:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\negative_branch_summary_vs_anchor.png`
- Legacy single-case qualitative figure:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\qualitative_e32n34_anchor_baseline_ensemble.png`
- Per-sample win-rate summary:
  - `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\per_sample_win_rate.png`

Supporting metadata:

- `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\figure_manifest.json`
- `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\closure_analysis_summary.json`
- `C:\Users\Jupyter\Desktop\TAES2026\results\closure_package\analysis_summary.md`

Method color convention:

- Anchor: blue
- Strongest baseline: orange
- Best enhancement / ensemble: green
