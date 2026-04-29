# Ireland-wide Round 10-A.2: Stronger Heterogeneity-Aware Decoder Experts

## Goal

Upgrade Round 10-A.1 without changing the nationwide APT backbone:

- richer heterogeneity descriptor
- partial late-decoder unfreeze
- stronger 2-expert decoder tails

All runs use the Ireland-wide harmonized `joint_6ch_time_mask` setting and initialize from the nationwide joint APT checkpoint.

## Variants

| Variant | Trainable params | Best epoch | Last epoch | Best val loss | Test RMSE | Test MAE | Test R2 | RMSE@t+10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nationwide joint anchor | full | 61 | 111 | 0.069340 | 1.565337 | 1.022135 | 0.926408 | 1.737347 |
| Round 10-A.1 `hed2` | 239,044 / 14,085,720 (1.70%) | 6 | 26 | 0.062673 | 1.566789 | 1.022416 | 0.926271 | 1.738972 |
| Round 10-A.2 base `hed2v2` | 525,381 / 14,261,272 (3.68%) | 51 | 71 | 0.068133 | 1.569789 | 1.025702 | 0.925988 | 1.741981 |
| Round 10-A.2 wide `hed2v2wide` | 693,509 / 14,429,400 (4.81%) | 42 | 62 | 0.067974 | 1.569283 | 1.024922 | 0.926036 | 1.741865 |

## Training Outcome

- `hed2v2` finished via early stopping at epoch 71 after 20 epochs without improvement.
- `hed2v2wide` finished via early stopping at epoch 62 after 20 epochs without improvement.
- Both runs were normal completed trainings, not interrupted checkpoint-only evaluations.

## Routing Diagnostics

### Validation split (`E32N34` only)

The validation split in the nationwide setting only contains the target tile `E32N34`, so routing variation there measures sample-level specialization only.

| Variant | Mean expert weights | Std expert weights |
| --- | --- | --- |
| `hed2v2` | `[0.492216, 0.507784]` | `[0.000021, 0.000021]` |
| `hed2v2wide` | `[0.492876, 0.507124]` | `[0.000020, 0.000020]` |

This is still effectively near-constant routing on the target-tile validation split.

### Train split (all 18 tiles)

| Variant | Overall mean | Overall std |
| --- | --- | --- |
| `hed2v2` | `[0.500361, 0.499639]` | `[0.015917, 0.015917]` |
| `hed2v2wide` | `[0.499393, 0.500607]` | `[0.014398, 0.014398]` |

Per-tile routing shows weak but real cross-tile differentiation:

- `hed2v2`:
  - `E32N36`: `[0.540388, 0.459612]`
  - `E31N36`: `[0.525524, 0.474476]`
  - `E33N35`: `[0.522867, 0.477133]`
  - `E33N36`: `[0.481271, 0.518729]`
- `hed2v2wide`:
  - `E32N36`: `[0.536195, 0.463805]`
  - `E33N35`: `[0.520673, 0.479327]`
  - `E31N36`: `[0.519935, 0.480065]`
  - `E33N36`: `[0.481529, 0.518471]`

So A.2 did begin to separate some training tiles, but that specialization did not transfer into a better `E32N34` forecasting result.

## Interpretation

Round 10-A.2 is not a collapse or instability failure. It is a controlled near-tie that still fails to beat the nationwide joint anchor.

The key diagnostic is:

- A.2 has more freedom than A.1
- train-time routing is no longer exactly `50/50`
- but validation/test on the target tile still stay slightly worse than the shared nationwide anchor

This suggests the current decoder-expert line is not yet translating heterogeneity-aware routing into measurable downstream gains on the target tile.

## Decision

- Do **not** expand Round 10-A.2 to 3 seeds.
- Keep the single-model mainline as the nationwide joint APT anchor:
  - `apt_multiscale_decoder_p4_ireland_u_6ch`
- If the expert line is revisited later, the next logical step is not more experts first, but stronger routing dynamics:
  - temperature annealing
  - sharper but still stable routing
  - richer sample-level heterogeneity signals
