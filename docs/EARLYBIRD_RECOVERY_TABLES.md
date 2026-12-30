# Playback and detection results

[Interpretation](EARLYBIRD_RECOVERY.md) · [Protocol](EARLYBIRD_RECOVERY_PROTOCOL.md) · [Source sensitivity](EARLYBIRD_RECOVERY_AUDIT.md) · [Feature study](EARLYBIRD_FEATURES.md) · [Processing cost](EARLYBIRD_FEATURE_COSTS.md)

Same 10,610 clips, 938 timed targets and three playback delays in milliseconds. Every pair of control counts lists ordinary speech first (10.357 h) and similar-sounding speech second (1.875 h). Limits are tested independently, using alert counts before merging edits. A tie in counts can hide different alerts or different amounts of audio removed.

## Measured processing costs

**Audible** counts words with no edit at all. **Covered** counts correct-class edits spanning at least the end of the first phoneme through the end of the word. **Full** requires a correct-class edit from the start. **Undetected** counts words without a matching alert even if some audio was incidentally muted. **Beyond** sums seconds still audible after the first sound. The columns overlap.

| ms | System | Audible ↓ | Covered ↑ | Full ↑ | Undetected ↓ | False ↓ | Beyond (s) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 500 | 94 | 1 | 375 | 26 / 9 | 152.80 |
| 100 | With verifier | 383 | 110 | 1 | 314 | 28 / 13 | 121.30 |
| 100 | Staged Nemotron | 387 | 7 | 1 | 61 | 26 / 13 | 151.38 |
| 250 | Adaptive Earlybird | 299 | 551 | 89 | 282 | 34 / 16 | 74.00 |
| 250 | With verifier | 299 | 586 | 159 | 301 | 33 / 14 | 69.35 |
| 250 | Staged Nemotron | 181 | 387 | 10 | 61 | 26 / 13 | 63.23 |
| 500 | Adaptive Earlybird | 268 | 658 | 648 | 268 | 33 / 14 | 61.60 |
| 500 | With verifier | 269 | 661 | 653 | 272 | 32 / 14 | 59.07 |
| 500 | Staged Nemotron | 101 | 739 | 721 | 61 | 26 / 13 | 34.32 |

## Which words changed?

Compare the main verifier against the named reference. **Rescued** counts previously untouched words with any new overlap. **Incidental** counts those with no matching edit overlapping the word. **Half** and **On time** count rescues with at least half muted and with correct first-sound coverage, respectively. **Lost** counts newly untouched words. **Net** subtracts lost from rescued. **Limits** passes only if neither control count increased.

| ms | Against | Rescued | Incidental | Half | On time | Lost | Net | Beyond saved (s) | Limits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 145 | 1 | 58 | 19 | 28 | 117 | +31.50 | no |
| 100 | Staged Nemotron | 130 | 1 | 60 | 35 | 126 | 4 | +30.08 | no |
| 250 | Adaptive Earlybird | 32 | 0 | 32 | 22 | 32 | 0 | +4.65 | yes |
| 250 | Staged Nemotron | 53 | 1 | 50 | 37 | 171 | -118 | -6.12 | no |
| 500 | Adaptive Earlybird | 46 | 0 | 46 | 45 | 47 | -1 | +2.53 | yes |
| 500 | Staged Nemotron | 23 | 1 | 22 | 22 | 191 | -168 | -24.75 | no |

The next table counts correct-class alerts. The second triplet adds the first-phoneme and through-end requirement. Gains and losses can involve previously partial edits.

| ms | Against | Detected + | Detected − | Net | Covered + | Covered − | Net covered |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 89 | 28 | 61 | 54 | 38 | 16 |
| 100 | Staged Nemotron | 5 | 258 | -253 | 108 | 5 | 103 |
| 250 | Adaptive Earlybird | 25 | 44 | -19 | 56 | 21 | 35 |
| 250 | Staged Nemotron | 5 | 245 | -240 | 274 | 75 | 199 |
| 500 | Adaptive Earlybird | 45 | 49 | -4 | 51 | 48 | 3 |
| 500 | Staged Nemotron | 7 | 218 | -211 | 70 | 148 | -78 |

## Timing and side effects

Arrival measures time from word onset to a matching decision becoming available, before the playback offset. It excludes missed detections. **Ends early** counts matches that started on time but stopped too soon. **Unpaired** counts extra alerts on timed positive clips, including duplicates. **Outside** measures edits beyond all annotated targets on these clips.

| ms | System | Median / P95 arrival (ms) | Late | Ends early | Unpaired | Outside (s) | False/h | Control audio removed (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 341.8 / 422.1 | 467 | 2 | 11 | 111.70 | 2.51 / 4.80 | 7.76 / 2.74 |
| 100 | With verifier | 263.1 / 422.8 | 514 | 0 | 12 | 110.24 | 2.70 / 6.93 | 8.18 / 4.02 |
| 100 | Staged Nemotron | 349.8 / 909.2 | 867 | 3 | 20 | 177.98 | 2.51 / 6.93 | 6.86 / 3.00 |
| 250 | Adaptive Earlybird | 263.2 / 501.8 | 102 | 3 | 16 | 131.32 | 3.28 / 8.53 | 15.24 / 7.12 |
| 250 | With verifier | 263.1 / 346.5 | 48 | 3 | 16 | 119.18 | 3.19 / 7.47 | 14.80 / 6.32 |
| 250 | Staged Nemotron | 349.8 / 909.2 | 480 | 10 | 20 | 208.38 | 2.51 / 6.93 | 10.58 / 4.54 |
| 500 | Adaptive Earlybird | 341.9 / 423.8 | 10 | 2 | 11 | 236.50 | 3.19 / 7.47 | 22.08 / 9.40 |
| 500 | With verifier | 264.7 / 423.3 | 2 | 3 | 12 | 240.96 | 3.09 / 7.47 | 21.80 / 9.68 |
| 500 | Staged Nemotron | 349.8 / 909.2 | 123 | 15 | 20 | 325.24 | 2.51 / 6.93 | 16.50 / 7.60 |

## Paired uncertainty

95% percentile intervals from 5,000 paired resamples. Groups keep linked speakers and recordings together. The recording-only analysis is a sensitivity check. Positive differences favor the verifier for fewer audible words and greater coverage, both in percentage points. Positive alert differences mean more false alerts per hour. Wide intervals crossing zero leave the direction unresolved.

| ms | Against | Unit | Target groups | Fewer audible | More covered | Ordinary/h | Similar/h |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | linked | 34 | +10.19 to +15.95 | -0.96 to +5.59 | -0.83 to +1.50 | -0.65 to +5.38 |
| 100 | Adaptive Earlybird | recording | 107 | +9.88 to +15.40 | -0.45 to +4.24 | -0.60 to +1.04 | -0.56 to +5.14 |
| 100 | Staged Nemotron | linked | 34 | -6.18 to +7.65 | +8.46 to +15.20 | -1.39 to +1.85 | -4.21 to +4.49 |
| 100 | Staged Nemotron | recording | 107 | -4.61 to +5.67 | +8.48 to +13.65 | -1.21 to +1.59 | -4.61 to +4.65 |
| 250 | Adaptive Earlybird | linked | 34 | -1.75 to +1.80 | +1.49 to +6.04 | -1.15 to +1.10 | -2.52 to +0.00 |
| 250 | Adaptive Earlybird | recording | 107 | -1.87 to +1.75 | +1.99 to +5.57 | -0.97 to +0.78 | -2.73 to +0.00 |
| 250 | Staged Nemotron | linked | 34 | -16.76 to -6.56 | +16.29 to +27.12 | -0.96 to +2.42 | -3.50 to +4.29 |
| 250 | Staged Nemotron | recording | 107 | -16.35 to -8.83 | +17.21 to +25.50 | -0.82 to +2.13 | -3.91 to +5.06 |
| 500 | Adaptive Earlybird | linked | 34 | -3.46 to +2.51 | -2.93 to +2.84 | -0.98 to +0.77 | -2.79 to +3.51 |
| 500 | Adaptive Earlybird | recording | 107 | -2.28 to +1.92 | -1.86 to +2.34 | -1.05 to +0.85 | -3.13 to +3.30 |
| 500 | Staged Nemotron | linked | 34 | -23.37 to -11.27 | -14.05 to -1.87 | -0.92 to +2.10 | -3.96 to +5.04 |
| 500 | Staged Nemotron | recording | 107 | -21.70 to -14.19 | -12.21 to -4.46 | -0.80 to +1.98 | -4.44 to +5.53 |

## Same processing time for everyone

Fixed 8 ms per decision update, with unchanged decisions and playback editor. This comparison separates processing times from detection differences.

| ms | System | Audible ↓ | Covered ↑ | Full ↑ | Undetected ↓ | False ↓ | Beyond (s) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 500 | 94 | 1 | 375 | 26 / 9 | 152.80 |
| 100 | With verifier | 383 | 110 | 1 | 314 | 28 / 13 | 121.28 |
| 100 | Staged Nemotron | 387 | 7 | 1 | 61 | 26 / 13 | 151.38 |
| 250 | Adaptive Earlybird | 299 | 551 | 89 | 282 | 34 / 16 | 74.00 |
| 250 | With verifier | 299 | 586 | 159 | 301 | 33 / 14 | 69.35 |
| 250 | Staged Nemotron | 181 | 433 | 10 | 61 | 26 / 13 | 60.52 |
| 500 | Adaptive Earlybird | 268 | 658 | 648 | 268 | 33 / 14 | 61.58 |
| 500 | With verifier | 269 | 661 | 653 | 272 | 32 / 14 | 59.07 |
| 500 | Staged Nemotron | 101 | 739 | 721 | 61 | 26 / 13 | 34.32 |

## Other frozen configurations

All were chosen on development. These are diagnostic comparisons. A favorable test result here is a hypothesis for a fresh set of shows. The direct head uses the same architecture with no first-stage scores. All second heads below combine evidence with the adaptive detector. Waiting uses the following available decision to check a candidate. Each row gets its own development threshold.

| ms | Setting | Audible | Covered | Full | Undetected | False | Beyond (s) | Meets adaptive / Nemotron limits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | With verifier | 383 | 110 | 1 | 314 | 28 / 13 | 121.30 | no / no |
| 100 | Adaptive limits | 383 | 110 | 1 | 314 | 28 / 13 | 121.30 | no / no |
| 100 | Conservative | 424 | 75 | 1 | 348 | 21 / 8 | 131.43 | yes / yes |
| 100 | Extra route | 496 | 94 | 1 | 373 | 27 / 9 | 151.28 | no / no |
| 100 | Threshold only | 510 | 93 | 1 | 383 | 24 / 9 | 153.97 | yes / yes |
| 100 | Class penalty allowed | 510 | 93 | 1 | 383 | 24 / 9 | 153.97 | yes / yes |
| 100 | Second direct head | 365 | 86 | 1 | 292 | 23 / 15 | 122.11 | no / no |
| 100 | Wait another tick | 400 | 37 | 0 | 339 | 23 / 13 | 128.46 | no / yes |
| 100 | Scores | 420 | 51 | 1 | 327 | 25 / 11 | 135.95 | no / yes |
| 100 | Scores + taps | 383 | 110 | 1 | 314 | 28 / 13 | 121.30 | no / no |
| 100 | Scores + spectrum | 410 | 57 | 1 | 318 | 29 / 11 | 132.86 | no / no |
| 100 | Scores + taps + spectrum | 380 | 103 | 1 | 313 | 25 / 14 | 122.33 | no / no |
| 100 | Threshold only, adaptive limits | 510 | 93 | 1 | 383 | 24 / 9 | 153.97 | yes / yes |
| 100 | Class penalty allowed, adaptive limits | 510 | 93 | 1 | 383 | 24 / 9 | 153.97 | yes / yes |
| 100 | Second direct head, adaptive limits | 365 | 86 | 1 | 292 | 23 / 15 | 122.11 | no / no |
| 100 | Wait another tick, adaptive limits | 400 | 37 | 0 | 339 | 23 / 13 | 128.46 | no / yes |
| 250 | With verifier | 299 | 586 | 159 | 301 | 33 / 14 | 69.35 | yes / no |
| 250 | Adaptive limits | 281 | 599 | 148 | 283 | 37 / 15 | 65.82 | no / no |
| 250 | Conservative | 340 | 537 | 95 | 339 | 22 / 12 | 79.03 | yes / yes |
| 250 | Extra route | 297 | 552 | 89 | 280 | 34 / 16 | 73.47 | yes / no |
| 250 | Threshold only | 454 | 393 | 37 | 434 | 16 / 8 | 110.74 | yes / yes |
| 250 | Class penalty allowed | 324 | 528 | 83 | 309 | 26 / 13 | 78.27 | yes / yes |
| 250 | Second direct head | 304 | 575 | 125 | 304 | 28 / 12 | 70.90 | yes / no |
| 250 | Wait another tick | 315 | 493 | 24 | 314 | 23 / 10 | 75.12 | yes / yes |
| 250 | Scores | 317 | 559 | 100 | 317 | 30 / 16 | 72.12 | yes / no |
| 250 | Scores + taps | 309 | 567 | 114 | 307 | 31 / 13 | 71.04 | yes / no |
| 250 | Scores + spectrum | 318 | 557 | 107 | 319 | 35 / 15 | 72.28 | no / no |
| 250 | Scores + taps + spectrum | 299 | 586 | 159 | 301 | 33 / 14 | 69.35 | yes / no |
| 250 | Threshold only, adaptive limits | 299 | 551 | 89 | 282 | 34 / 16 | 74.00 | yes / no |
| 250 | Class penalty allowed, adaptive limits | 295 | 560 | 101 | 280 | 37 / 14 | 71.19 | no / no |
| 250 | Second direct head, adaptive limits | 293 | 589 | 122 | 292 | 31 / 15 | 69.98 | yes / no |
| 250 | Wait another tick, adaptive limits | 284 | 514 | 35 | 284 | 31 / 12 | 70.25 | yes / no |
| 500 | With verifier | 269 | 661 | 653 | 272 | 32 / 14 | 59.07 | yes / no |
| 500 | Adaptive limits | 259 | 670 | 666 | 262 | 28 / 13 | 57.96 | yes / no |
| 500 | Conservative | 293 | 637 | 633 | 296 | 22 / 11 | 64.94 | yes / yes |
| 500 | Extra route | 267 | 659 | 649 | 267 | 33 / 14 | 61.14 | yes / no |
| 500 | Threshold only | 363 | 558 | 551 | 363 | 18 / 8 | 83.18 | yes / yes |
| 500 | Class penalty allowed | 282 | 640 | 634 | 285 | 30 / 11 | 62.43 | yes / no |
| 500 | Second direct head | 266 | 663 | 659 | 269 | 26 / 12 | 59.12 | yes / yes |
| 500 | Wait another tick | 285 | 644 | 632 | 287 | 26 / 12 | 62.09 | yes / yes |
| 500 | Scores | 282 | 643 | 635 | 285 | 31 / 13 | 62.10 | yes / no |
| 500 | Scores + taps | 283 | 647 | 643 | 285 | 27 / 11 | 62.36 | yes / no |
| 500 | Scores + spectrum | 300 | 627 | 617 | 303 | 25 / 9 | 67.90 | yes / yes |
| 500 | Scores + taps + spectrum | 269 | 661 | 653 | 272 | 32 / 14 | 59.07 | yes / no |
| 500 | Threshold only, adaptive limits | 268 | 658 | 648 | 268 | 33 / 14 | 61.60 | yes / no |
| 500 | Class penalty allowed, adaptive limits | 261 | 663 | 652 | 264 | 29 / 11 | 58.66 | yes / no |
| 500 | Second direct head, adaptive limits | 249 | 681 | 676 | 252 | 32 / 14 | 55.35 | yes / no |
| 500 | Wait another tick, adaptive limits | 262 | 669 | 655 | 264 | 38 / 15 | 58.07 | no / no |

## By word

Explicit language. Positive net means fewer completely audible words compared with adaptive Earlybird. Small categories can change sharply on a handful of examples.

| ms | Token | Count | Rescued | Lost | Net | Covered before | Covered after | Still audible | Beyond saved (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | asshole | 11 | 1 | 0 | 1 | 0 | 0 | 6 | +0.20 |
| 100 | bitch | 45 | 5 | 1 | 4 | 1 | 0 | 30 | +0.44 |
| 100 | damn | 78 | 7 | 3 | 4 | 8 | 5 | 43 | +0.86 |
| 100 | fuck | 192 | 49 | 1 | 48 | 19 | 48 | 86 | +7.55 |
| 100 | fucking | 317 | 69 | 0 | 69 | 13 | 31 | 47 | +25.69 |
| 100 | shit | 295 | 14 | 23 | -9 | 53 | 26 | 171 | -3.24 |
| 250 | asshole | 11 | 1 | 0 | 1 | 3 | 4 | 6 | +0.57 |
| 250 | bitch | 45 | 0 | 0 | 0 | 5 | 5 | 29 | +0.04 |
| 250 | damn | 78 | 2 | 4 | -2 | 32 | 37 | 38 | +0.38 |
| 250 | fuck | 192 | 11 | 4 | 7 | 108 | 124 | 63 | +1.57 |
| 250 | fucking | 317 | 17 | 3 | 14 | 222 | 248 | 42 | +5.49 |
| 250 | shit | 295 | 1 | 21 | -20 | 181 | 168 | 121 | -3.40 |
| 500 | asshole | 11 | 1 | 0 | 1 | 5 | 6 | 5 | +0.46 |
| 500 | bitch | 45 | 4 | 0 | 4 | 18 | 22 | 23 | +0.80 |
| 500 | damn | 78 | 2 | 0 | 2 | 45 | 49 | 29 | +0.48 |
| 500 | fuck | 192 | 23 | 0 | 23 | 121 | 143 | 47 | +3.67 |
| 500 | fucking | 317 | 16 | 0 | 16 | 264 | 283 | 31 | +5.71 |
| 500 | shit | 295 | 0 | 47 | -47 | 205 | 158 | 134 | -8.59 |

## Separate feature experiment

All seven heads see an update every 80 ms, share a 240 ms hold and use 8 ms of processing time. Each sees only the available prefix. No text fallback, no adaptive endpoint. These are diagnostic probes of saved features. Use the first table for the deployed baseline comparison.

| ms | System | Audible ↓ | Covered ↑ | Full ↑ | Undetected ↓ | False ↓ | Beyond (s) ↓ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Stock Earlybird taps | 438 | 20 | 1 | 404 | 16 / 8 | 141.42 |
| 100 | Nemotron 16 | 282 | 61 | 2 | 228 | 37 / 14 | 110.50 |
| 100 | Nemotron 24 | 702 | 9 | 1 | 579 | 30 / 4 | 186.16 |
| 100 | 16 + 24 | 310 | 55 | 0 | 264 | 27 / 14 | 116.53 |
| 100 | 16 + 24 + spectrum | 344 | 46 | 1 | 300 | 29 / 7 | 122.78 |
| 100 | 16 + 24 + Earlybird scores | 288 | 83 | 0 | 251 | 31 / 9 | 111.42 |
| 100 | 16 + 24 + scores + spectrum | 342 | 56 | 0 | 308 | 20 / 8 | 122.64 |
| 250 | Stock Earlybird taps | 397 | 474 | 98 | 398 | 19 / 8 | 92.32 |
| 250 | Nemotron 16 | 215 | 605 | 169 | 215 | 38 / 11 | 54.06 |
| 250 | Nemotron 24 | 595 | 130 | 12 | 458 | 32 / 6 | 153.24 |
| 250 | 16 + 24 | 222 | 604 | 160 | 223 | 33 / 15 | 57.61 |
| 250 | 16 + 24 + spectrum | 224 | 564 | 109 | 183 | 38 / 10 | 59.73 |
| 250 | 16 + 24 + Earlybird scores | 226 | 606 | 198 | 224 | 35 / 9 | 58.99 |
| 250 | 16 + 24 + scores + spectrum | 273 | 562 | 160 | 273 | 26 / 9 | 67.80 |
| 500 | Stock Earlybird taps | 335 | 572 | 554 | 337 | 21 / 4 | 76.93 |
| 500 | Nemotron 16 | 206 | 700 | 669 | 206 | 29 / 11 | 45.73 |
| 500 | Nemotron 24 | 393 | 444 | 336 | 392 | 29 / 4 | 95.05 |
| 500 | 16 + 24 | 166 | 717 | 692 | 167 | 26 / 8 | 42.33 |
| 500 | 16 + 24 + spectrum | 188 | 694 | 671 | 188 | 30 / 8 | 45.60 |
| 500 | 16 + 24 + Earlybird scores | 175 | 709 | 686 | 176 | 27 / 6 | 44.80 |
| 500 | 16 + 24 + scores + spectrum | 199 | 674 | 654 | 201 | 21 / 7 | 50.74 |

## Uninterrupted replay

A 19.29-minute stream joins excerpts without resetting state. Its 116 annotated targets overlap the evaluation corpus. Coverage requires matching alerts. Clean time is audio muted on control excerpts. A shorter duration can reflect fewer cuts or shorter cuts. The separate runs have different processing times. The 16 + 24 head uses one full-precision Nemotron encoder without the transcript decoder.

| ms | System | Audible | Covered | Full | Beyond (s) | Clean (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 76 | 4 | 0 | 21.52 | 0.94 |
| 100 | With verifier | 55 | 8 | 0 | 17.85 | 0.78 |
| 100 | Staged Nemotron | 64 | 0 | 0 | 21.09 | 2.02 |
| 100 | Second direct head, adaptive limits | 53 | 5 | 0 | 17.85 | 0.78 |
| 100 | Wait another tick, adaptive limits | 63 | 4 | 0 | 18.87 | 0.40 |
| 100 | Nemotron 16 + 24 | 58 | 3 | 0 | 18.24 | 0.30 |
| 250 | Adaptive Earlybird | 44 | 59 | 11 | 11.94 | 1.28 |
| 250 | With verifier | 43 | 58 | 18 | 11.06 | 0.54 |
| 250 | Staged Nemotron | 28 | 22 | 0 | 11.18 | 2.52 |
| 250 | Second direct head, adaptive limits | 42 | 59 | 13 | 11.47 | 1.20 |
| 250 | Wait another tick, adaptive limits | 45 | 46 | 3 | 11.70 | 0.62 |
| 250 | Nemotron 16 + 24 | 44 | 51 | 14 | 11.79 | 0.85 |
| 500 | Adaptive Earlybird | 43 | 73 | 71 | 10.31 | 1.74 |
| 500 | With verifier | 39 | 75 | 74 | 9.36 | 1.74 |
| 500 | Staged Nemotron | 12 | 83 | 79 | 4.14 | 3.28 |
| 500 | Second direct head, adaptive limits | 39 | 76 | 75 | 9.16 | 1.74 |
| 500 | Wait another tick, adaptive limits | 38 | 78 | 74 | 9.12 | 1.66 |
| 500 | Nemotron 16 + 24 | 32 | 73 | 70 | 8.49 | 2.09 |

## Reproducibility

Generated with `python -m detection.recovery.report`. Main configuration digest `f10bd5a46b5200db61f67f6dec139e4f6da55aa30afe3b761400b86f226f81a8`, test features `5dd3a51c2a4e3275c7446b61ad23b9374487e8c0cd85a569b9dd7500a0547e62`, timing check `cfb26f16597b73201643cc314da81fa568eef35dabe78f30f95b01f660b29686`. The local results folder also contains clip-level edits for every configuration.
