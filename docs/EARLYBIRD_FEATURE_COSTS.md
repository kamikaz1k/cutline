# Can the feature combinations meet playback deadlines?

This timing analysis follows the [fixed-cost feature experiment](EARLYBIRD_FEATURES.md). All seven probes keep their original decisions, thresholds, single training seed and fixed 240 ms hold. Only service time changes. No test observation is used to change a classifier. The comparison is exploratory because it was added after the 8 ms results were known.

## Timing assumptions

The same 710,968 updates were previously timed for both Earlybird and full-precision Nemotron. The [replay code](../detection/recovery/budget.py) checks the audio order, weight digest, each timing shard and its original alert times. It charges the full recorded path, including its original downstream work, then adds 1 ms per step for a new head and interface. For predictions that consume both encoders, add both recorded times on each step. Carry any backlog until the next clip boundary. The layer-16-only case also pays for all 24 layers. The timing comparison does not assume that the model can be truncated for free.

| Charged path including 1 ms | Median (ms) | P95 (ms) | P99 (ms) |
| --- | --- | --- | --- |
| Earlybird | 3.37 | 5.79 | 7.58 |
| Full Nemotron | 13.46 | 15.30 | 17.50 |
| Full Nemotron + Earlybird | 16.17 | 19.13 | 22.26 |

The two encoders were timed in different runs. Their combined times are a scenario, not measurements of the integrated model or a phone. A dedicated implementation might remove unused work or might encounter memory contention. The probes use saved quantized activations. Their decisions have not been verified against a live full-precision dual encoder. Treat this as a guide for the next experiment.

## Paired changes against measured adaptive Earlybird

Positive net means fewer fully audible words. Positive coverage change means more correct first-sound passes. **False** shows ordinary / similar counts. **Within** requires neither count to increase over adaptive Earlybird. See the [primary results](EARLYBIRD_RECOVERY_TABLES.md) for the separate comparison with staged Nemotron.

| ms | Inputs | Covered | Full | Audible | Rescued | Lost | Net | Coverage change | False | Within |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Stock Earlybird taps | 20 | 1 | 438 | 136 | 74 | 62 | -74 | 16 / 8 | yes |
| 100 | Nemotron 16 | 60 | 2 | 282 | 259 | 41 | 218 | -34 | 37 / 14 | no |
| 100 | Nemotron 24 | 8 | 1 | 702 | 85 | 287 | -202 | -86 | 30 / 4 | no |
| 100 | 16 + 24 | 55 | 0 | 310 | 250 | 60 | 190 | -39 | 27 / 14 | no |
| 100 | 16 + 24 + spectrum | 45 | 1 | 344 | 224 | 68 | 156 | -49 | 29 / 7 | no |
| 100 | 16 + 24 + Earlybird scores | 81 | 0 | 288 | 242 | 30 | 212 | -13 | 31 / 9 | no |
| 100 | 16 + 24 + scores + spectrum | 55 | 0 | 342 | 210 | 52 | 158 | -39 | 20 / 8 | yes |
| 250 | Stock Earlybird taps | 474 | 98 | 397 | 28 | 126 | -98 | -77 | 19 / 8 | yes |
| 250 | Nemotron 16 | 560 | 169 | 215 | 143 | 59 | 84 | 9 | 38 / 11 | no |
| 250 | Nemotron 24 | 102 | 12 | 596 | 55 | 352 | -297 | -449 | 32 / 6 | yes |
| 250 | 16 + 24 | 565 | 160 | 222 | 146 | 69 | 77 | 14 | 33 / 15 | yes |
| 250 | 16 + 24 + spectrum | 501 | 109 | 224 | 139 | 64 | 75 | -50 | 38 / 10 | no |
| 250 | 16 + 24 + Earlybird scores | 566 | 198 | 226 | 116 | 43 | 73 | 15 | 35 / 9 | no |
| 250 | 16 + 24 + scores + spectrum | 525 | 160 | 273 | 102 | 76 | 26 | -26 | 26 / 9 | yes |
| 500 | Stock Earlybird taps | 572 | 554 | 335 | 26 | 93 | -67 | -86 | 21 / 4 | yes |
| 500 | Nemotron 16 | 700 | 669 | 206 | 128 | 66 | 62 | 42 | 29 / 11 | yes |
| 500 | Nemotron 24 | 443 | 336 | 393 | 89 | 214 | -125 | -215 | 29 / 4 | yes |
| 500 | 16 + 24 | 717 | 692 | 166 | 150 | 48 | 102 | 59 | 26 / 8 | yes |
| 500 | 16 + 24 + spectrum | 694 | 671 | 188 | 142 | 62 | 80 | 36 | 30 / 8 | yes |
| 500 | 16 + 24 + Earlybird scores | 709 | 685 | 175 | 126 | 33 | 93 | 51 | 27 / 6 | yes |
| 500 | 16 + 24 + scores + spectrum | 674 | 654 | 199 | 115 | 46 | 69 | 16 | 21 / 7 | yes |

## Sensitivity to processing time

Each cell gives words covered / words left fully audible. The fixed 8, 20 and 40 ms scenarios assume the same service time for every update. The last column uses the archived service traces described above. Edit rounding can produce abrupt changes at a boundary.

| ms | Inputs | 8 ms | 20 ms | 40 ms | Trace scenario |
| --- | --- | --- | --- | --- | --- |
| 100 | Stock Earlybird taps | 20 / 438 | 20 / 438 | 6 / 440 | 20 / 438 |
| 100 | Nemotron 16 | 61 / 282 | 61 / 282 | 35 / 284 | 60 / 282 |
| 100 | Nemotron 24 | 9 / 702 | 9 / 702 | 7 / 702 | 8 / 702 |
| 100 | 16 + 24 | 55 / 310 | 55 / 310 | 33 / 312 | 55 / 310 |
| 100 | 16 + 24 + spectrum | 46 / 344 | 46 / 344 | 29 / 347 | 45 / 344 |
| 100 | 16 + 24 + Earlybird scores | 83 / 288 | 83 / 288 | 47 / 289 | 81 / 288 |
| 100 | 16 + 24 + scores + spectrum | 56 / 342 | 56 / 342 | 34 / 345 | 55 / 342 |
| 250 | Stock Earlybird taps | 474 / 397 | 428 / 397 | 362 / 400 | 474 / 397 |
| 250 | Nemotron 16 | 605 / 215 | 560 / 215 | 495 / 224 | 560 / 215 |
| 250 | Nemotron 24 | 130 / 595 | 102 / 596 | 78 / 655 | 102 / 596 |
| 250 | 16 + 24 | 604 / 222 | 565 / 222 | 496 / 236 | 565 / 222 |
| 250 | 16 + 24 + spectrum | 564 / 224 | 501 / 224 | 427 / 246 | 501 / 224 |
| 250 | 16 + 24 + Earlybird scores | 606 / 226 | 567 / 226 | 515 / 232 | 566 / 226 |
| 250 | 16 + 24 + scores + spectrum | 562 / 273 | 526 / 273 | 473 / 283 | 525 / 273 |
| 500 | Stock Earlybird taps | 572 / 335 | 572 / 335 | 568 / 335 | 572 / 335 |
| 500 | Nemotron 16 | 700 / 206 | 700 / 206 | 696 / 206 | 700 / 206 |
| 500 | Nemotron 24 | 444 / 393 | 444 / 393 | 422 / 393 | 443 / 393 |
| 500 | 16 + 24 | 717 / 166 | 717 / 166 | 715 / 166 | 717 / 166 |
| 500 | 16 + 24 + spectrum | 694 / 188 | 694 / 188 | 692 / 188 | 694 / 188 |
| 500 | 16 + 24 + Earlybird scores | 709 / 175 | 709 / 175 | 705 / 175 | 709 / 175 |
| 500 | 16 + 24 + scores + spectrum | 674 / 199 | 674 / 199 | 672 / 199 | 674 / 199 |

## Paired uncertainty and collateral effects

Intervals use 5,000 paired resamples of linked speaker and recording groups. They show differences from adaptive Earlybird in percentage points. Alert rate changes are per hour. Positive saved seconds mean less target leakage. Positive control time means more clean audio removed. These pointwise intervals omit model-training and timing uncertainty.

| ms | Inputs | Net pp | Coverage pp | Ordinary/h | Similar/h | Beyond saved (s) | Extra control time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Stock Earlybird taps | +3.98 to +11.59 | -11.63 to -4.90 | -1.99 to +0.28 | -3.60 to +2.23 | +11.38 | -4.20 |
| 100 | Nemotron 16 | +17.01 to +29.04 | -7.02 to -1.20 | +0.00 to +2.55 | -1.43 to +7.08 | +42.24 | +3.34 |
| 100 | Nemotron 24 | -26.07 to -18.51 | -12.63 to -5.96 | -0.85 to +1.67 | -6.37 to +0.61 | -33.40 | -1.10 |
| 100 | 16 + 24 | +13.07 to +26.73 | -7.47 to -1.58 | -0.92 to +1.45 | -1.16 to +7.06 | +36.25 | +1.28 |
| 100 | 16 + 24 + spectrum | +9.72 to +22.79 | -8.01 to -2.35 | -1.12 to +2.08 | -4.44 to +1.83 | +29.96 | -0.26 |
| 100 | 16 + 24 + Earlybird scores | +18.66 to +27.10 | -4.71 to +1.65 | -0.63 to +1.73 | -3.84 to +4.71 | +41.06 | +0.80 |
| 100 | 16 + 24 + scores + spectrum | +12.56 to +22.58 | -7.16 to -1.52 | -1.46 to +0.50 | -3.24 to +2.46 | +29.96 | -2.56 |
| 250 | Stock Earlybird taps | -12.65 to -7.94 | -10.17 to -6.31 | -2.26 to -0.55 | -7.09 to -1.65 | -18.32 | -11.06 |
| 250 | Nemotron 16 | +3.89 to +13.50 | -5.22 to +5.63 | -0.85 to +1.84 | -6.61 to +1.24 | +17.75 | -1.96 |
| 250 | Nemotron 24 | -36.57 to -27.76 | -54.79 to -44.13 | -1.35 to +1.00 | -10.14 to -0.61 | -83.76 | -7.12 |
| 250 | 16 + 24 | +2.67 to +13.50 | -3.86 to +6.25 | -1.26 to +1.32 | -4.45 to +4.22 | +14.42 | -2.08 |
| 250 | 16 + 24 + spectrum | +3.11 to +12.62 | -10.11 to -1.16 | -0.84 to +1.88 | -6.93 to +0.56 | +10.88 | -2.54 |
| 250 | 16 + 24 + Earlybird scores | +4.23 to +11.08 | -2.99 to +3.69 | -0.74 to +1.05 | -7.34 to +0.00 | +13.30 | -3.52 |
| 250 | 16 + 24 + scores + spectrum | -1.02 to +6.07 | -6.95 to +0.09 | -1.61 to +0.28 | -7.17 to +0.00 | +4.43 | -7.42 |
| 500 | Stock Earlybird taps | -10.23 to -5.75 | -12.61 to -7.58 | -2.25 to -0.28 | -9.35 to -2.03 | -15.33 | -15.10 |
| 500 | Nemotron 16 | +1.97 to +10.45 | -1.01 to +8.88 | -1.67 to +1.00 | -6.07 to +2.92 | +15.87 | -5.00 |
| 500 | Nemotron 24 | -18.43 to -9.88 | -28.75 to -18.58 | -1.83 to +0.87 | -10.07 to -1.16 | -33.49 | -10.18 |
| 500 | 16 + 24 | +6.07 to +14.16 | +1.16 to +9.96 | -2.22 to +1.35 | -6.12 to -0.52 | +19.27 | -9.86 |
| 500 | 16 + 24 + spectrum | +2.46 to +12.29 | -3.05 to +8.68 | -1.96 to +1.45 | -7.05 to +0.00 | +16.00 | -6.64 |
| 500 | 16 + 24 + Earlybird scores | +6.55 to +12.37 | +2.28 to +8.30 | -1.67 to +0.60 | -8.14 to -0.59 | +16.80 | -8.68 |
| 500 | 16 + 24 + scores + spectrum | +3.86 to +9.58 | -2.06 to +4.59 | -2.30 to -0.09 | -7.14 to -0.60 | +10.84 | -12.52 |
