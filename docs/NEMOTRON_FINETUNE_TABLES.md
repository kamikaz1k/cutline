# Fine-tuning Nemotron for earlier detection

[Summary](NEMOTRON_FINETUNE.md) · [Protocol](NEMOTRON_FINETUNE_PROTOCOL.md) · [Replay](NEMOTRON_FINETUNE_REPLAY.md)

All 10,610 test clips. 938 timed words, 930 with a first-sound alignment. The other eight require the entire word. Ordinary speech covers 10.3573 hours and the separate soundalike set covers 1.8751 hours. Each delay is an added playback buffer. The model has access only to audio received by its decision tick.

## All primary comparisons

† marks each fixed reference. **Within** means neither negative group exceeded its reference. On time allows the first sound. Full covers the entire word. Both require the correct class. Heard counts completely audible targets after all edits. Miss counts targets without a matching alert. Those categories overlap. False counts ordinary / similar alerts before merging. Unpaired counts extra alerts on clips with timed targets. Clean s is the total duration muted across both negative groups. Tail s is the total target audio still audible after the first sound.

| ms | System | Within | On time | Full | Heard | Miss | False | Unpaired | Clean s | Tail s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird † | yes | 94 | 1 | 500 | 375 | 26 / 9 | 11 | 10.50 | 152.80 |
| 100 | Staged Nemotron | no | 7 | 1 | 387 | 61 | 26 / 13 | 20 | 9.86 | 151.38 |
| 100 | Main verifier | no | 110 | 1 | 383 | 314 | 28 / 13 | 12 | 12.20 | 121.30 |
| 100 | Verifier at Adaptive limits | no | 110 | 1 | 383 | 314 | 28 / 13 | 12 | 12.20 | 121.30 |
| 100 | Direct at Adaptive limits | no | 86 | 1 | 365 | 292 | 23 / 15 | 11 | 11.54 | 122.11 |
| 100 | Frozen control | no | 54 | 0 | 399 | 330 | 22 / 10 | 9 | 8.94 | 130.99 |
| 100 | **Tuned Nemotron** | yes | 76 | 0 | 361 | 335 | 23 / 9 | 10 | 9.00 | 119.31 |
| 250 | Adaptive Earlybird | no | 551 | 89 | 299 | 282 | 34 / 16 | 16 | 22.36 | 74.00 |
| 250 | Staged Nemotron | yes | 387 | 10 | 181 | 61 | 26 / 13 | 20 | 15.12 | 63.23 |
| 250 | Main verifier | no | 586 | 159 | 299 | 301 | 33 / 14 | 16 | 21.12 | 69.35 |
| 250 | Verifier at Adaptive limits | no | 599 | 148 | 281 | 283 | 37 / 15 | 15 | 23.18 | 65.82 |
| 250 | Direct at Adaptive limits † | yes | 589 | 122 | 293 | 292 | 31 / 15 | 18 | 20.52 | 69.98 |
| 250 | Frozen control | yes | 497 | 134 | 267 | 269 | 19 / 9 | 13 | 11.72 | 68.63 |
| 250 | **Tuned Nemotron** | yes | 539 | 184 | 268 | 256 | 14 / 8 | 17 | 8.84 | 66.76 |
| 500 | Adaptive Earlybird | no | 658 | 648 | 268 | 268 | 33 / 14 | 11 | 31.48 | 61.60 |
| 500 | Staged Nemotron † | yes | 739 | 721 | 101 | 61 | 26 / 13 | 20 | 24.10 | 34.32 |
| 500 | Main verifier | no | 661 | 653 | 269 | 272 | 32 / 14 | 12 | 31.48 | 59.07 |
| 500 | Verifier at Adaptive limits | no | 670 | 666 | 259 | 262 | 28 / 13 | 14 | 27.84 | 57.96 |
| 500 | Direct at Adaptive limits | no | 681 | 676 | 249 | 252 | 32 / 14 | 15 | 31.50 | 55.35 |
| 500 | Frozen control | yes | 641 | 591 | 260 | 260 | 12 / 8 | 12 | 13.72 | 57.98 |
| 500 | **Tuned Nemotron** | yes | 680 | 645 | 225 | 225 | 10 / 9 | 11 | 12.58 | 50.64 |

## Changes on the same words

Every row compares the primary tuned model with the listed system. Gained and lost count on-time words. Touched counts previously untouched words now muted at least partly. Escaped counts the reverse. Fewer heard is their difference. More matches counts the net change in matched words regardless of deadline. Saved s measures the reduction in audible tail speech.

| ms | Against | Gained | Lost | Net on time | Touched | Escaped | Fewer heard | More matches | Saved s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird † | 53 | 71 | -18 | 219 | 80 | +139 | +40 | +33.49 |
| 100 | Frozen control | 30 | 8 | +22 | 56 | 18 | +38 | -5 | +11.68 |
| 100 | Staged Nemotron | 72 | 3 | +69 | 126 | 100 | +26 | -274 | +32.07 |
| 100 | Main verifier | 40 | 74 | -34 | 129 | 107 | +22 | -21 | +1.99 |
| 250 | Direct at Adaptive limits † | 93 | 143 | -50 | 113 | 88 | +25 | +36 | +3.22 |
| 250 | Frozen control | 69 | 27 | +42 | 28 | 29 | -1 | +13 | +1.87 |
| 250 | Adaptive Earlybird | 115 | 127 | -12 | 121 | 90 | +31 | +26 | +7.24 |
| 250 | Staged Nemotron | 231 | 79 | +152 | 45 | 132 | -87 | -195 | -3.53 |
| 250 | Main verifier | 98 | 145 | -47 | 119 | 88 | +31 | +45 | +2.59 |
| 500 | Staged Nemotron † | 58 | 117 | -59 | 26 | 150 | -124 | -164 | -16.32 |
| 500 | Frozen control | 55 | 16 | +39 | 49 | 14 | +35 | +35 | +7.34 |
| 500 | Adaptive Earlybird | 112 | 90 | +22 | 123 | 80 | +43 | +43 | +10.96 |
| 500 | Main verifier | 124 | 105 | +19 | 135 | 91 | +44 | +47 | +8.43 |

## Sampling uncertainty

Paired 95% percentile intervals from 5,000 resamples of linked recording and speaker groups. The 938 targets span 34 groups. The first three metrics are percentage points. Positive values favor the tuned model on those metrics. For excess false alerts per hour, positive means worse. These intervals condition on the selected training run. They do not cover variation across seeds or model searches.

| ms | Against | Net pp | On time 95% | Fewer heard 95% | Extra ordinary/h | Extra similar/h |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird † | -1.92 | -6.07 to +1.51 | +6.80 to +21.53 | -1.60 to +1.40 | -4.10 to +4.40 |
| 100 | Frozen control | +2.35 | +0.84 to +4.50 | +1.93 to +6.71 | -0.59 to +0.92 | -2.46 to +1.32 |
| 100 | Staged Nemotron | +7.36 | +4.84 to +10.21 | +0.09 to +7.09 | -1.86 to +1.51 | -6.35 to +1.74 |
| 250 | Direct at Adaptive limits † | -5.33 | -13.13 to +2.49 | -3.69 to +8.75 | -2.64 to -0.55 | -6.85 to -0.47 |
| 250 | Frozen control | +4.48 | +0.00 to +8.46 | -2.05 to +1.61 | -1.20 to +0.10 | -1.95 to +0.00 |
| 250 | Adaptive Earlybird | -1.28 | -8.67 to +6.56 | -1.70 to +8.88 | -3.03 to -0.66 | -7.98 to -0.59 |
| 250 | Staged Nemotron | +16.20 | +10.46 to +20.47 | -13.05 to -5.75 | -2.49 to +0.30 | -6.28 to +0.63 |
| 500 | Staged Nemotron † | -6.29 | -10.03 to -2.77 | -15.77 to -9.87 | -2.95 to +0.00 | -5.80 to +1.51 |
| 500 | Frozen control | +4.16 | +1.67 to +5.73 | +2.69 to +5.07 | -0.78 to +0.33 | +0.00 to +1.77 |
| 500 | Adaptive Earlybird | +2.35 | -3.38 to +7.38 | -0.44 to +8.82 | -3.28 to -0.93 | -5.56 to +0.00 |

## What happened to clean speech

Rates and durations list ordinary / similar. Extra s measures speech muted outside the annotated targets on timed positive clips. The 13 target clips without timestamps are excluded from target recall and both control groups. Their alerts appear separately.

| ms | System | Alerts/h | Muted s | Extra s | Untimed alerts |
| --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird † | 2.51 / 4.80 | 7.76 / 2.74 | 111.70 | 4 |
| 100 | Staged Nemotron | 2.51 / 6.93 | 6.86 / 3.00 | 177.98 | 9 |
| 100 | Main verifier | 2.70 / 6.93 | 8.18 / 4.02 | 110.24 | 6 |
| 100 | Verifier at Adaptive limits | 2.70 / 6.93 | 8.18 / 4.02 | 110.24 | 6 |
| 100 | Direct at Adaptive limits | 2.22 / 8.00 | 6.92 / 4.62 | 115.42 | 7 |
| 100 | Frozen control | 2.12 / 5.33 | 6.16 / 2.78 | 102.08 | 6 |
| 100 | **Tuned Nemotron** | 2.22 / 4.80 | 6.40 / 2.60 | 93.04 | 4 |
| 250 | Adaptive Earlybird | 3.28 / 8.53 | 15.24 / 7.12 | 131.32 | 7 |
| 250 | Staged Nemotron | 2.51 / 6.93 | 10.58 / 4.54 | 208.38 | 9 |
| 250 | Main verifier | 3.19 / 7.47 | 14.80 / 6.32 | 119.18 | 8 |
| 250 | Verifier at Adaptive limits | 3.57 / 8.00 | 16.44 / 6.74 | 122.58 | 7 |
| 250 | Direct at Adaptive limits † | 2.99 / 8.00 | 13.86 / 6.66 | 123.10 | 7 |
| 250 | Frozen control | 1.83 / 4.80 | 7.90 / 3.82 | 119.78 | 8 |
| 250 | **Tuned Nemotron** | 1.35 / 4.27 | 5.46 / 3.38 | 121.72 | 9 |
| 500 | Adaptive Earlybird | 3.19 / 7.47 | 22.08 / 9.40 | 236.50 | 7 |
| 500 | Staged Nemotron † | 2.51 / 6.93 | 16.50 / 7.60 | 325.24 | 9 |
| 500 | Main verifier | 3.09 / 7.47 | 21.80 / 9.68 | 240.96 | 8 |
| 500 | Verifier at Adaptive limits | 2.70 / 6.93 | 18.98 / 8.86 | 244.86 | 8 |
| 500 | Direct at Adaptive limits | 3.09 / 7.47 | 21.94 / 9.56 | 248.96 | 7 |
| 500 | Frozen control | 1.16 / 4.27 | 8.14 / 5.58 | 243.78 | 9 |
| 500 | **Tuned Nemotron** | 0.97 / 4.80 | 6.42 / 6.16 | 255.68 | 9 |

A lower count can mask new mistakes. Each row below counts distinct control clips with at least one alert from the prior winner or the primary tuned model.

| ms | Kind | Previous | Tuned | Shared | New | Removed |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | ordinary | 26 | 23 | 2 | 21 | 24 |
| 100 | confusable | 9 | 9 | 3 | 6 | 6 |
| 250 | ordinary | 31 | 14 | 3 | 11 | 28 |
| 250 | confusable | 14 | 8 | 5 | 3 | 9 |
| 500 | ordinary | 26 | 10 | 4 | 6 | 22 |
| 500 | confusable | 13 | 9 | 4 | 5 | 9 |

## By word against the previous best

The two F-word forms share one detection class. This table separates the surface forms. Small classes have wide uncertainty.

| ms | Word | n | Prior on time | Tuned on time | Change | Prior heard | Tuned heard | Saved s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | asshole | 11 | 0 | 0 | +0 | 7 | 9 | -0.40 |
| 100 | bitch | 45 | 1 | 0 | -1 | 34 | 36 | -0.24 |
| 100 | damn | 78 | 8 | 0 | -8 | 47 | 55 | -2.02 |
| 100 | fuck | 192 | 19 | 31 | +12 | 134 | 76 | +6.98 |
| 100 | fucking | 317 | 13 | 11 | -2 | 116 | 64 | +23.29 |
| 100 | shit | 295 | 53 | 34 | -19 | 162 | 121 | +5.88 |
| 250 | asshole | 11 | 3 | 3 | +0 | 8 | 7 | -0.13 |
| 250 | bitch | 45 | 6 | 4 | -2 | 29 | 26 | +0.79 |
| 250 | damn | 78 | 34 | 29 | -5 | 36 | 32 | -0.10 |
| 250 | fuck | 192 | 116 | 119 | +3 | 69 | 58 | +1.54 |
| 250 | fucking | 317 | 240 | 219 | -21 | 53 | 44 | +1.14 |
| 250 | shit | 295 | 190 | 165 | -25 | 98 | 101 | -0.02 |
| 500 | asshole | 11 | 6 | 4 | -2 | 2 | 7 | -1.41 |
| 500 | bitch | 45 | 16 | 19 | +3 | 14 | 23 | -0.34 |
| 500 | damn | 78 | 43 | 47 | +4 | 19 | 30 | -0.68 |
| 500 | fuck | 192 | 152 | 125 | -27 | 21 | 58 | -4.35 |
| 500 | fucking | 317 | 276 | 268 | -8 | 15 | 41 | -5.11 |
| 500 | shit | 295 | 246 | 217 | -29 | 30 | 66 | -4.43 |

## All preset limits

The primary comparison was chosen on development data. Other rows show the effect of preselected limits. They are sensitivity checks. Picking a winner from these test scores would require a new evaluation set.

| ms | Encoder | Preset | Epoch | Within | On time | Full | Heard | Miss | False | Unpaired | Clean s | Tail s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Frozen | Primary | 12 | no | 54 | 0 | 399 | 330 | 22 / 10 | 9 | 8.94 | 130.99 |
| 100 | Frozen | Strict | 12 | yes | 39 | 1 | 475 | 415 | 13 / 8 | 5 | 5.82 | 138.40 |
| 100 | Frozen | Previous matched | 12 | no | 74 | 0 | 357 | 290 | 34 / 14 | 11 | 13.82 | 121.37 |
| 100 | Frozen | Adaptive limits | 12 | no | 74 | 0 | 357 | 290 | 34 / 14 | 11 | 13.82 | 121.37 |
| 100 | Tuned | Primary | 12 | yes | 76 | 0 | 361 | 335 | 23 / 9 | 10 | 9.00 | 119.31 |
| 100 | Tuned | Strict | 12 | yes | 59 | 2 | 357 | 315 | 21 / 9 | 9 | 8.44 | 124.56 |
| 100 | Tuned | Previous matched | 12 | no | 119 | 2 | 321 | 289 | 34 / 13 | 12 | 13.36 | 108.52 |
| 100 | Tuned | Adaptive limits | 12 | no | 119 | 2 | 321 | 289 | 34 / 13 | 12 | 13.36 | 108.52 |
| 250 | Frozen | Primary | 8 | yes | 497 | 134 | 267 | 269 | 19 / 9 | 13 | 11.72 | 68.63 |
| 250 | Frozen | Strict | 12 | yes | 411 | 150 | 434 | 415 | 13 / 8 | 5 | 8.68 | 102.44 |
| 250 | Frozen | Previous matched | 8 | yes | 530 | 156 | 241 | 243 | 28 / 12 | 18 | 17.00 | 62.57 |
| 250 | Frozen | Adaptive limits | 8 | yes | 530 | 156 | 241 | 243 | 28 / 12 | 18 | 17.00 | 62.57 |
| 250 | Tuned | Primary | 8 | yes | 539 | 184 | 268 | 256 | 14 / 8 | 17 | 8.84 | 66.76 |
| 250 | Tuned | Strict | 12 | yes | 486 | 144 | 313 | 314 | 21 / 9 | 9 | 12.48 | 74.51 |
| 250 | Tuned | Previous matched | 8 | yes | 582 | 230 | 245 | 247 | 22 / 8 | 16 | 12.76 | 60.60 |
| 250 | Tuned | Adaptive limits | 8 | yes | 582 | 230 | 245 | 247 | 22 / 8 | 16 | 12.76 | 60.60 |
| 500 | Frozen | Primary | 8 | yes | 641 | 591 | 260 | 260 | 12 / 8 | 12 | 13.72 | 57.98 |
| 500 | Frozen | Strict | 12 | yes | 585 | 542 | 319 | 317 | 9 / 5 | 7 | 9.24 | 71.42 |
| 500 | Frozen | Previous matched | 8 | yes | 703 | 665 | 206 | 207 | 23 / 11 | 18 | 23.16 | 46.99 |
| 500 | Frozen | Adaptive limits | 8 | yes | 703 | 665 | 206 | 207 | 23 / 11 | 18 | 23.16 | 46.99 |
| 500 | Tuned | Primary | 8 | yes | 680 | 645 | 225 | 225 | 10 / 9 | 11 | 12.58 | 50.64 |
| 500 | Tuned | Strict | 8 | yes | 614 | 552 | 293 | 291 | 7 / 5 | 10 | 8.04 | 63.22 |
| 500 | Tuned | Previous matched | 8 | no | 718 | 685 | 188 | 187 | 27 / 11 | 15 | 25.74 | 43.74 |
| 500 | Tuned | Adaptive limits | 8 | no | 718 | 685 | 188 | 187 | 27 / 11 | 15 | 25.74 | 43.74 |

## Why the primary detector missed the deadline

Each target appears once. No match means no associated correct-class alert. Late at zero means the decision tick itself missed the last safe edit even with instantaneous inference. Service late means the recorded processing allowance pushed the start beyond that deadline. Short means the edit started in time and ended too soon. The categories use the original selected alerts.

| ms | On time | No match | Late at zero | Service late | Short |
| --- | --- | --- | --- | --- | --- |
| 100 | 76 | 335 | 475 | 49 | 3 |
| 250 | 539 | 256 | 106 | 29 | 8 |
| 500 | 680 | 225 | 21 | 3 | 9 |

A post hoc sensitivity check holds each alert fixed and varies the processing time per update. The 20 ms safety margin and 20 ms edit grid make coverage change in steps. Zero is a diagnostic for these decisions, never a forecast for faster hardware.

| ms | 0 ms | 8 ms | 10 ms | 12 ms | 20 ms | 40 ms | Trace |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 125 | 76 | 76 | 76 | 76 | 53 | 76 |
| 250 | 567 | 567 | 567 | 539 | 539 | 488 | 539 |
| 500 | 683 | 680 | 680 | 680 | 680 | 675 | 680 |

## Processing versus playback delay

The trace for the two new systems is the previous FP16 Nemotron timing plus a 1 ms allowance. Median 13.46 ms, p95 15.30 ms and p99 17.50 ms across 710,968 updates. Prior systems keep their original replay costs. The common scenario instead charges 8 ms for every system. The uninterrupted check measures actual service in a separate run.

| ms | System | 8 ms on time | 8 ms full | 8 ms heard | Trace on time | Trace full | Trace heard |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 94 | 1 | 500 | 94 | 1 | 500 |
| 100 | Staged Nemotron | 7 | 1 | 387 | 7 | 1 | 387 |
| 100 | Main verifier | 110 | 1 | 383 | 110 | 1 | 383 |
| 100 | Verifier at Adaptive limits | 110 | 1 | 383 | 110 | 1 | 383 |
| 100 | Direct at Adaptive limits | 86 | 1 | 365 | 86 | 1 | 365 |
| 100 | Frozen control | 55 | 0 | 399 | 54 | 0 | 399 |
| 100 | **Tuned Nemotron** | 76 | 0 | 361 | 76 | 0 | 361 |
| 250 | Adaptive Earlybird | 551 | 89 | 299 | 551 | 89 | 299 |
| 250 | Staged Nemotron | 433 | 10 | 181 | 387 | 10 | 181 |
| 250 | Main verifier | 586 | 159 | 299 | 586 | 159 | 299 |
| 250 | Verifier at Adaptive limits | 599 | 148 | 281 | 599 | 148 | 281 |
| 250 | Direct at Adaptive limits | 589 | 122 | 293 | 589 | 122 | 293 |
| 250 | Frozen control | 552 | 134 | 267 | 497 | 134 | 267 |
| 250 | **Tuned Nemotron** | 567 | 184 | 268 | 539 | 184 | 268 |
| 500 | Adaptive Earlybird | 658 | 648 | 268 | 658 | 648 | 268 |
| 500 | Staged Nemotron | 739 | 721 | 101 | 739 | 721 | 101 |
| 500 | Main verifier | 661 | 653 | 269 | 661 | 653 | 269 |
| 500 | Verifier at Adaptive limits | 670 | 666 | 259 | 670 | 666 | 259 |
| 500 | Direct at Adaptive limits | 681 | 676 | 249 | 681 | 676 | 249 |
| 500 | Frozen control | 641 | 591 | 260 | 641 | 591 | 260 |
| 500 | **Tuned Nemotron** | 680 | 645 | 225 | 680 | 645 | 225 |

Decision latency is time from word onset to alert readiness, including queueing and processing on the trace. It excludes the playback buffer. Percentiles condition on a matched alert, including late ones.

| ms | System | Matched | Late start | Short end | Median ms | p95 ms |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 563 | 467 | 2 | 341.8 | 422.1 |
| 100 | Staged Nemotron | 877 | 867 | 3 | 349.8 | 909.2 |
| 100 | Main verifier | 624 | 514 | 0 | 263.1 | 422.8 |
| 100 | Verifier at Adaptive limits | 624 | 514 | 0 | 263.1 | 422.8 |
| 100 | Direct at Adaptive limits | 646 | 560 | 0 | 263.5 | 422.8 |
| 100 | Frozen control | 608 | 552 | 2 | 273.7 | 513.8 |
| 100 | **Tuned Nemotron** | 603 | 524 | 3 | 273.3 | 432.7 |
| 250 | Adaptive Earlybird | 656 | 102 | 3 | 263.2 | 501.8 |
| 250 | Staged Nemotron | 877 | 480 | 10 | 349.8 | 909.2 |
| 250 | Main verifier | 637 | 48 | 3 | 263.1 | 346.5 |
| 250 | Verifier at Adaptive limits | 655 | 53 | 3 | 263.1 | 371.8 |
| 250 | Direct at Adaptive limits | 646 | 54 | 3 | 263.3 | 422.8 |
| 250 | Frozen control | 669 | 165 | 7 | 273.9 | 433.4 |
| 250 | **Tuned Nemotron** | 682 | 135 | 8 | 273.5 | 513.0 |
| 500 | Adaptive Earlybird | 670 | 10 | 2 | 341.9 | 423.8 |
| 500 | Staged Nemotron | 877 | 123 | 15 | 349.8 | 909.2 |
| 500 | Main verifier | 666 | 2 | 3 | 264.7 | 423.3 |
| 500 | Verifier at Adaptive limits | 676 | 3 | 3 | 264.6 | 423.0 |
| 500 | Direct at Adaptive limits | 686 | 2 | 3 | 264.7 | 423.0 |
| 500 | Frozen control | 678 | 30 | 7 | 274.5 | 593.7 |
| 500 | **Tuned Nemotron** | 713 | 24 | 9 | 274.1 | 514.9 |

## Sensitivity to the source mix

Each linked speaker group counts once here. The final column gives the net number of on-time words gained over the prior winner when each of the 34 groups is left out in turn.

| ms | Groups gaining | Groups losing | Net change with one group out |
| --- | --- | --- | --- |
| 100 | 8 | 10 | -22 to +0 |
| 250 | 5 | 15 | -76 to -27 |
| 500 | 7 | 12 | -61 to -40 |

## Development decisions

764 timed development occurrences at a fixed 16 ms service cost. The hold column gives a fixed duration or the continuation threshold / padding in ms. Thresholds here are rounded for display. The [selection file](../artifacts/detection/nemotron-finetune/selection.json) contains exact values.

| ms | Checkpoint | Evidence | Smoothing | Penalty | Threshold | Hold | On time | False |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | frozen12 | middle | 0.22 | 0.0 | 6.59099 | -3 / 80 | 52 | 14 / 3 |
| 100 | tuned12 | broad | 0.0 | 1.0 | 6.28824 | -3 / 80 | 74 | 14 / 4 |
| 250 | frozen8 | broad | 0.22 | 1.0 | 4.45487 | 1 / 160 | 462 | 16 / 3 |
| 250 | tuned8 | middle | 0.22 | 2.0 | 4.43935 | 1 / 160 | 497 | 16 / 4 |
| 500 | frozen8 | deadline | 0.22 | 2.0 | 4.79909 | 1 / 160 | 549 | 14 / 2 |
| 500 | tuned8 | deadline | 0.22 | 1.0 | 4.71558 | 1 / 160 | 578 | 14 / 2 |

## Uninterrupted playback

The same 19.29 minutes and 236 excerpts as the preceding study. The 116 timed words here also appear in the main test. Isolated gives the number covered on time on this exact subset with clip resets. The other columns use one stream with no resets. Prior and tuned detectors ran separately on the Mac. The strict and matched variants replay the same measured step times for their respective encoders. Control seconds measure muted time on negative excerpts, including possible boundary spillover. The small subset cannot establish a new false-alert rate.

| ms | System | Isolated | On time | Full | Heard | Matched | Control s | Tail s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 4 | 4 | 0 | 76 | 58 | 0.94 | 21.52 |
| 100 | **Tuned Nemotron** | 4 | 7 | 0 | 65 | 65 | 0.88 | 19.32 |
| 100 | Tuned, strict | — | 6 | 0 | 68 | 64 | 0.74 | 19.83 |
| 100 | Tuned, matched | — | 9 | 0 | 58 | 68 | 0.88 | 18.69 |
| 100 | Tuned at fixed 8 ms | — | 8 | 1 | 60 | 65 | 1.10 | 17.95 |
| 100 | Tuned without queue | — | 7 | 0 | 60 | 65 | 0.96 | 18.76 |
| 250 | Direct at Adaptive limits | 65 | 59 | 13 | 42 | 76 | 1.20 | 11.47 |
| 250 | **Tuned Nemotron** | 55 | 53 | 16 | 44 | 77 | 1.50 | 11.77 |
| 250 | Tuned, strict | — | 40 | 12 | 55 | 64 | 1.02 | 14.63 |
| 250 | Tuned, matched | — | 54 | 19 | 45 | 75 | 1.54 | 12.01 |
| 250 | Tuned at fixed 8 ms | — | 58 | 26 | 42 | 77 | 1.58 | 10.70 |
| 250 | Tuned without queue | — | 55 | 17 | 42 | 77 | 1.50 | 11.31 |
| 500 | Staged Nemotron | 80 | 83 | 79 | 12 | 110 | 3.28 | 4.14 |
| 500 | **Tuned Nemotron** | 78 | 67 | 66 | 41 | 79 | 2.68 | 10.23 |
| 500 | Tuned, strict | — | 65 | 62 | 46 | 74 | 2.46 | 10.93 |
| 500 | Tuned, matched | — | 72 | 70 | 35 | 83 | 2.72 | 9.39 |
| 500 | Tuned at fixed 8 ms | — | 71 | 70 | 39 | 79 | 2.70 | 9.79 |
| 500 | Tuned without queue | — | 69 | 69 | 40 | 79 | 2.68 | 9.95 |

Unmatched alerts on the continuous stream, grouped by the excerpt playing at the input tick. There are 60 ordinary and 60 similar-sounding excerpts. Alerts associated with a preceding word are excluded. A mute can extend into adjacent speech, so control duration and control alert counts need not move together. The counts are independent of the mute grid. The continuous subset is a check on the main benchmark.

| ms | System | Ordinary | Similar | Target clips | Gaps | Total |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 1 | 1 | 1 | 0 | 3 |
| 100 | Tuned primary | 1 | 2 | 1 | 0 | 4 |
| 100 | Tuned matched | 1 | 2 | 1 | 0 | 4 |
| 100 | Tuned strict | 1 | 1 | 1 | 0 | 3 |
| 250 | Direct at Adaptive limits | 1 | 1 | 3 | 0 | 5 |
| 250 | Tuned primary | 2 | 1 | 2 | 0 | 5 |
| 250 | Tuned matched | 2 | 1 | 1 | 0 | 4 |
| 250 | Tuned strict | 1 | 1 | 1 | 0 | 3 |
| 500 | Staged Nemotron | 3 | 0 | 3 | 0 | 6 |
| 500 | Tuned primary | 2 | 1 | 1 | 0 | 4 |
| 500 | Tuned matched | 2 | 1 | 1 | 0 | 4 |
| 500 | Tuned strict | 2 | 1 | 1 | 0 | 4 |

Each update included newly arrived PCM, the causal encoder, the CPU head and all primary rules using that checkpoint. The test excludes warmup and deliberate pacing. It simulates a serial queue at the original arrival times. RTF divides mean service time by 80 ms. Slow counts individual steps exceeding 80 ms. Queue columns count total service plus backlog exceeding the indicated time.

| Checkpoint | Median | p95 | p99 | Mean | RTF | Slow | Queue >80 | Queue >250 | Max wait ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tuned12 | 19.35 | 55.34 | 109.51 | 25.23 | 0.32 | 302 | 687 | 191 | 1112.3 |
| tuned8 | 19.18 | 52.56 | 104.67 | 24.88 | 0.31 | 271 | 570 | 222 | 2506.7 |

## Exploratory 10 ms mute starts

This check followed the main test. The new edit rule rounds each start up to the next 10 ms boundary inside the same audio block. It retains the 20 ms safety margin, classifier update times, hold duration, processing costs, serial queue and alert thresholds. An edit can start at most 10 ms earlier. No new detection is created. All 18 historical systems and seven layer experiments were also checked on the finer grid. The best eligible prior system at each delay was unchanged. Each row compares with the old winner using the same finer grid. The last column is the paired 95% interval in percentage points.

| ms | Preset | Prior | Tuned | Change | Within | Full | Heard | False | Prior false | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Primary | 102 | 76 | -26 | yes | 0 | 361 | 23 / 9 | 26 / 9 | -6.90 to +0.82 |
| 100 | Previous matched | 102 | 119 | +17 | no | 2 | 321 | 34 / 13 | 26 / 9 | -2.49 to +5.63 |
| 250 | Primary | 589 | 552 | -37 | yes | 184 | 268 | 14 / 8 | 31 / 15 | -11.63 to +3.74 |
| 250 | Previous matched | 589 | 597 | +8 | yes | 230 | 245 | 22 / 8 | 31 / 15 | -6.16 to +6.73 |
| 500 | Primary | 741 | 680 | -61 | yes | 645 | 225 | 10 / 9 | 26 / 13 | -10.17 to -3.07 |
| 500 | Previous matched | 741 | 718 | -23 | no | 685 | 188 | 27 / 11 | 26 / 13 | -4.96 to +0.65 |

At 250 ms the matched preset went from 582 to 597 on time. The comparison with Direct at 10 ms includes 113 gained and 105 lost. The 95% interval for the original 20 ms comparison was -7.64 to +5.27 points. For both grids the false-alert rate difference intervals are -1.89 to +0.33 ordinary and -6.94 to -0.47 similar alerts per hour. At 10 ms the new detector muted 13.06 s of controls against 20.52 s. It muted 118.36 s outside the targets on timed positive clips against 123.10 s.

| Word | n | Prior on time | Tuned on time | Change | Prior heard | Tuned heard | Tail s saved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| asshole | 11 | 3 | 3 | +0 | 8 | 8 | -0.15 |
| bitch | 45 | 6 | 5 | -1 | 29 | 26 | +0.92 |
| damn | 78 | 34 | 30 | -4 | 36 | 31 | +0.34 |
| fuck | 192 | 116 | 119 | +3 | 69 | 60 | +1.60 |
| fucking | 317 | 240 | 235 | -5 | 53 | 43 | +2.76 |
| shit | 295 | 190 | 205 | +15 | 98 | 77 | +4.89 |

The frozen encoder with its own matched preset covered 552 words with 28 / 12 false alerts. Tuning gained 45 words. The paired 95% interval for the change was +2.33 to +7.13 percentage points. Each encoder used its own development-selected rule.

The matched preset trades some old false alerts for new ones. The distinct clip counts below hold for both mute grids at 250 ms.

| Control | Previous clips | Tuned clips | Both | New | Removed |
| --- | --- | --- | --- | --- | --- |
| ordinary | 31 | 22 | 2 | 20 | 29 |
| confusable | 14 | 8 | 5 | 3 | 9 |

These results are sensitive to onset alignment. All 938 word starts lie on the 20 ms grid and 468 first-sound boundaries fall halfway between its ticks. This is an engineering hypothesis to validate on new audio.

### Same uninterrupted excerpts with 10 ms starts

The 250 ms Direct run retained edits but did not save every CPU time. Its original coverage is a lower bound on the same alerts with finer starts. A 1 ms charge at every update gives the earliest possible edit at 10 ms resolution for any positive service time. This gives an upper bound on matched coverage. All other systems use their own retained per-update or per-alert timing. The tuned 10 ms player also reproduced every scored output sample with its bounded queue.

| ms | System | On time | Full | Heard | Control s | Tail s |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 4 | 0 | 74 | 0.94 | 21.29 |
| 100 | Tuned primary | 7 | 0 | 65 | 0.88 | 19.19 |
| 100 | Tuned matched | 9 | 0 | 58 | 0.88 | 18.53 |
| 250 | Prior, original grid | 59 | 13 | 42 | 1.20 | 11.47 |
| 250 | Prior upper bound | 62 | 16 | 42 | 1.24 | 11.27 |
| 250 | Tuned primary | 54 | 16 | 44 | 1.53 | 11.64 |
| 250 | Tuned matched | 54 | 19 | 45 | 1.57 | 11.88 |
| 500 | Staged Nemotron | 83 | 79 | 12 | 3.29 | 4.06 |
| 500 | Tuned primary | 68 | 66 | 41 | 2.68 | 10.20 |
| 500 | Tuned matched | 73 | 70 | 35 | 2.72 | 9.34 |

## Complete word mutes at 250 ms

On the original grid the matched preset fully muted 141 words that Direct had only partly muted or left audible. It lost full coverage on 33. The paired 95% interval for the change was +8.97 to +14.39 percentage points across 34 linked speaker groups. This secondary outcome is stricter than allowing the first sound through. The two measures can move in different directions.

## How sensitive is the 250 ms result to processing time?

This diagnostic applies identical costs to all three detectors. It reuses the 938 isolated words, their alerts and the five subsequent opportunities to extend a mute. Each of the first three columns fixes service at the indicated time. For the last two columns, each alert is placed at every possible starting point of a six-update window from the 250 ms Mac measurement. The last column includes the actual serial backlog. The preceding column omits that backlog. The final two columns are expected on-time counts under those assumptions. They are not further measurements of the detectors on new audio.

| Edit ms | System | 8 ms | 13 ms | 21 ms | Service only | With queue |
| --- | --- | --- | --- | --- | --- | --- |
| 20 | Direct | 589 | 541 | 541 | 519.6 | 509.6 |
| 20 | Tuned primary | 567 | 539 | 539 | 521.3 | 511.5 |
| 20 | Tuned matched | 612 | 582 | 582 | 564.5 | 554.0 |
| 10 | Direct | 589 | 567 | 541 | 539.0 | 528.7 |
| 10 | Tuned primary | 567 | 552 | 539 | 532.1 | 522.0 |
| 10 | Tuned matched | 612 | 597 | 582 | 576.0 | 565.4 |

The 14,499 timing windows overlap. 0.0% of the updates were ready within 10 ms of arrival and 53.7% within 20 ms. This assumes the timing distribution is independent of the word and the point in the clip. Direct normally uses a smaller model. Giving it the same costs is only a check on decision timing. Changing processing costs cannot change the count of alerts prior to editing.

## Provenance

Training run `run-cb394b86a45819`, development selection `9847b98a02f8ec4cf7e3b6644c90b0757ecdb4a45e489ab4c7113c7a73b47d61` and [test comparison](../artifacts/detection/nemotron-finetune/results/comparison.json) `86270734659480e746ed2af12e1988c67e89fa7a894e095e558591608105a6cb`.

Generated by [report.py](../detection/nemotune/report.py) from the local replay and [timing audit](../detection/nemotune/audit.py).
