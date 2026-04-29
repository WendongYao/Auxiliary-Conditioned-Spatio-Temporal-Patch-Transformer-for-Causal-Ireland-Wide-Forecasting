# External Phase I Summary

## Scope

Phase I was executed as a protocol-matched external target validation package: for each selected target tile, we ran (1) local single-tile APT, (2) regional multi-tile APT, and (3) regional AC-STGCN under the same 6-channel causal U-only setup. This is not a frozen zero-shot transfer test; it is a matched external retraining comparison designed to test whether the multi-tile APT line remains beneficial away from E32N34.

## Overall Reading

Regional multi-tile APT outperformed local single-tile APT on 4/4 target tiles and outperformed regional AC-STGCN on 3/4 target tiles.

## Selected Target Tiles

- `E30N34` (Ireland): pool = `E30N34, E31N34, E30N33, E30N35, E29N34, E31N35`. Ireland lowland / coastal-leaning candidate with strong coverage and a dense nearby pool.
- `E33N36` (Ireland): pool = `E33N36, E32N36, E33N35, E32N35, E32N37`. Ireland more northeasterly / less E32N34-like candidate with high coverage and an adequate pool.
- `E35N33` (UK): pool = `E35N33, E35N32, E35N34, E34N33, E36N33, E34N32`. UK lower-latitude candidate with excellent coverage and a dense local pool.
- `E34N38` (UK): pool = `E34N38, E34N37, E34N39, E35N38, E33N38, E35N37`. UK higher-latitude / more complex cluster candidate with excellent coverage and many nearby tiles.

**Phase I verdict:** Go: the external validation is directionally strong enough to support inclusion as a supplementary external validation package.

## Table A. Complete Main Summary

| Region | Target tile | Model | Training pool | RMSE | MAE | R2 | RMSE@t+10 | Best epoch | Notes |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Ireland | E30N34 | Local single-tile APT | target tile only | 1.820444 | 1.290540 | 0.928517 | 1.991331 | 79 |  |
| Ireland | E30N34 | Regional multi-tile APT | local regional pool | 1.771455 | 1.248412 | 0.932313 | 1.909885 | 82 |  |
| Ireland | E30N34 | AC-STGCN | local regional pool | 1.889434 | 1.350097 | 0.922997 | 2.102161 | 19 |  |
| Ireland | E33N36 | Local single-tile APT | target tile only | 1.962297 | 1.430097 | 0.941012 | 2.115405 | 138 |  |
| Ireland | E33N36 | Regional multi-tile APT | local regional pool | 1.903250 | 1.404316 | 0.944509 | 2.008664 | 106 |  |
| Ireland | E33N36 | AC-STGCN | local regional pool | 1.979153 | 1.457666 | 0.939994 | 2.105078 | 15 |  |
| UK | E34N38 | Local single-tile APT | target tile only | 1.846612 | 1.347058 | 0.935368 | 2.183658 | 76 |  |
| UK | E34N38 | Regional multi-tile APT | local regional pool | 1.818145 | 1.326151 | 0.937346 | 2.139541 | 91 |  |
| UK | E34N38 | AC-STGCN | local regional pool | 1.803680 | 1.314043 | 0.938339 | 2.130875 | 3 |  |
| UK | E35N33 | Local single-tile APT | target tile only | 1.709595 | 1.230163 | 0.846994 | 1.873188 | 75 |  |
| UK | E35N33 | Regional multi-tile APT | local regional pool | 1.666296 | 1.198907 | 0.854646 | 1.804840 | 68 |  |
| UK | E35N33 | AC-STGCN | local regional pool | 1.721532 | 1.243076 | 0.844850 | 1.912468 | 8 |  |

## Table B. Delta Summary

> Lower is better; negative deltas indicate improvement.

| Region | Target tile | Delta RMSE (multi-tile APT - single-tile APT) | Delta RMSE@t+10 | Delta RMSE (multi-tile APT - AC-STGCN) | Delta RMSE@t+10 | Main reading |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Ireland | E30N34 | -0.048989 | -0.081446 | -0.117979 | -0.192275 | multi-tile APT best |
| Ireland | E33N36 | -0.059047 | -0.106740 | -0.075903 | -0.096414 | multi-tile APT best |
| UK | E34N38 | -0.028467 | -0.044117 | 0.014465 | 0.008667 | helps vs local, but AC-STGCN slightly better |
| UK | E35N33 | -0.043299 | -0.068348 | -0.055235 | -0.107628 | multi-tile APT best |

## Table C. Paper-Ready Compact RMSE Table

| Region | Target tile | Single-tile APT | Multi-tile APT | AC-STGCN | Main reading |
| --- | --- | ---: | ---: | ---: | --- |
| Ireland | E30N34 | 1.820444 | 1.771455 | 1.889434 | multi-tile APT best |
| Ireland | E33N36 | 1.962297 | 1.903250 | 1.979153 | multi-tile APT best |
| UK | E34N38 | 1.846612 | 1.818145 | 1.803680 | helps vs local, but AC-STGCN slightly better |
| UK | E35N33 | 1.709595 | 1.666296 | 1.721532 | multi-tile APT best |
| Mean | -- | 1.834737 | 1.789787 | 1.848450 | -- |

## Tile-wise Reading

- `E30N34` (Ireland): multi-tile APT best; multi-tile APT changed RMSE by -0.048989 vs local single-tile APT and by -0.117979 vs AC-STGCN.
- `E33N36` (Ireland): multi-tile APT best; multi-tile APT changed RMSE by -0.059047 vs local single-tile APT and by -0.075903 vs AC-STGCN.
- `E34N38` (UK): helps vs local, but AC-STGCN slightly better; multi-tile APT changed RMSE by -0.028467 vs local single-tile APT and by 0.014465 vs AC-STGCN.
- `E35N33` (UK): multi-tile APT best; multi-tile APT changed RMSE by -0.043299 vs local single-tile APT and by -0.055235 vs AC-STGCN.

## Go / No-Go Decision

The predefined Phase I go criteria were: at least 3/4 tiles where multi-tile APT beats local single-tile APT, or at least 3/4 tiles where multi-tile APT beats AC-STGCN.

Observed counts: `4/4` vs local single-tile APT and `3/4` vs AC-STGCN.

**Decision:** Go: the external validation is directionally strong enough to support inclusion as a supplementary external validation package.
