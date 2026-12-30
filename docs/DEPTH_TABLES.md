# E13 · Depth benchmark tables

[Short report](DEPTH_RESULTS.md) · [Design](DEPTH_PROTOCOL.md) · [Timing](DEPTH_TIMING.md) · [Validation](DEPTH_VALIDATION.md) · [Weight precision](DEPTH_PRECISION.md) · [Primary CSV](../artifacts/detection/depth/w4/comparison.csv) · [FP16 CSV](../artifacts/detection/depth/w16/comparison.csv)

## Reference and interpretation

Same 10,610 clips and 938 timed words. A correct-class edit must cover everything from the end of the first phoneme until word end. Eight missing opening boundaries require the whole word. Whole means a correct-class full cover. Untouched means no part muted, including by another trigger. Extra counts unpaired triggers on positive clips.

Alerts are ordinary / soundalike before merging on 10.36 / 1.88 hours. Both are separate hard limits. Match requires the earlier catch count and both limits. 95% means at least 95% of that count rounded up with both limits met. Within means both limits held but coverage was below 95%. Over means at least one limit failed. Net is the difference in timely catches.

| ms | Reference | MB | In time | 95% floor | Whole | Untouched | Limits | Extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Tuned 20 ms | 1178.8 | 156 | 149 | 3 | 389 | 24 / 4 | 11 |
| 250 | Tuned 20 ms | 1178.8 | 602 | 572 | 312 | 238 | 21 / 5 | 13 |
| 500 | Original + text | 398.7 | 741 | 704 | 721 | 101 | 26 / 13 | 20 |

## Primary 4-bit results

Layers × pass identifies a checkpoint. The pass can vary by delay based solely on the development ranking. The entries below use one file per row. Model file sizes are decimal MB and exclude software, working memory and teacher models.

| ms | Layers × pass | MB | In time | Rate | Whole | Untouched | Alerts | Extra | Net | Limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | 244.4 | 124 | 13.2% | 3 | 455 | 29 / 6 | 14 | -32 | over |
| 100 | 12 × 8 | 187.6 | 71 | 7.6% | 1 | 363 | 26 / 8 | 14 | -85 | over |
| 100 | 8 × 12 | 130.8 | 71 | 7.6% | 0 | 459 | 24 / 10 | 14 | -85 | over |
| 100 | 6 × 8 | 102.4 | 33 | 3.5% | 0 | 490 | 26 / 6 | 12 | -123 | over |
| 250 | 16 × 8 | 244.4 | 525 | 56.0% | 286 | 359 | 32 / 9 | 18 | -77 | over |
| 250 | 12 × 8 | 187.6 | 562 | 59.9% | 242 | 315 | 31 / 8 | 14 | -40 | over |
| 250 | 8 × 8 | 130.8 | 487 | 51.9% | 226 | 407 | 27 / 6 | 16 | -115 | over |
| 250 | 6 × 8 | 102.4 | 442 | 47.1% | 171 | 386 | 25 / 9 | 12 | -160 | over |
| 500 | 16 × 8 | 244.4 | 624 | 66.5% | 603 | 294 | 36 / 7 | 19 | -117 | over |
| 500 | 12 × 8 | 187.6 | 634 | 67.6% | 629 | 297 | 34 / 8 | 16 | -107 | over |
| 500 | 8 × 8 | 130.8 | 555 | 59.2% | 552 | 376 | 21 / 7 | 13 | -186 | within |
| 500 | 6 × 8 | 102.4 | 531 | 56.6% | 526 | 400 | 22 / 9 | 12 | -210 | within |

### Gains, losses and uncertainty

Each word is paired with the same word in the reference. The first interval measures the change in percentage points of timely coverage. The others measure changes in false alerts per hour. All use 5,000 paired bootstrap samples with speaker grouping. There are 34 target groups, 136 ordinary groups and 113 soundalike groups. The intervals are exploratory, with no adjustment across comparisons.

| ms | Layers × pass | Gained | Lost | Δ pp | 95% interval, pp | Ordinary Δ / h | Similar Δ / h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | 46 | 78 | -3.4 | -6.0 to -1.0 | -1.3 to +2.3 | -2.6 to +5.3 |
| 100 | 12 × 8 | 30 | 115 | -9.1 | -12.3 to -6.2 | -1.4 to +1.7 | -0.7 to +4.8 |
| 100 | 8 × 12 | 30 | 115 | -9.1 | -12.8 to -6.0 | -1.4 to +1.2 | -1.4 to +7.2 |
| 100 | 6 × 8 | 14 | 137 | -13.1 | -17.0 to -11.1 | -1.1 to +1.4 | -2.7 to +4.4 |
| 250 | 16 × 8 | 69 | 146 | -8.2 | -12.4 to -4.4 | -0.2 to +2.4 | -1.6 to +6.6 |
| 250 | 12 × 8 | 77 | 117 | -4.3 | -7.5 to -1.1 | -0.3 to +2.1 | -1.2 to +4.4 |
| 250 | 8 × 8 | 69 | 184 | -12.3 | -18.4 to -5.8 | -0.9 to +1.8 | -2.9 to +4.0 |
| 250 | 6 × 8 | 64 | 224 | -17.1 | -22.6 to -11.0 | -0.7 to +1.6 | -1.1 to +5.1 |
| 500 | 16 × 8 | 63 | 180 | -12.5 | -17.3 to -5.9 | -0.2 to +2.3 | -7.7 to +1.5 |
| 500 | 12 × 8 | 52 | 159 | -11.4 | -14.7 to -7.5 | -0.1 to +1.7 | -6.7 to +0.6 |
| 500 | 8 × 8 | 41 | 227 | -19.8 | -24.0 to -12.3 | -2.3 to +1.2 | -8.1 to +1.1 |
| 500 | 6 × 8 | 39 | 249 | -22.4 | -28.1 to -15.6 | -2.1 to +1.5 | -6.5 to +1.2 |

### Where coverage is lost

No match means no corresponding correct-class alert. Late starts after the allowed opening. Short starts in time but releases before the end. Audible tail is the total audio left exposed beyond the first sound. Control cuts count seconds removed on ordinary and similar speech combined.

| ms | Layers × pass | No match | Late | Short | Total missed | Audible tail, s | Control cuts, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | 433 | 381 | 0 | 814 | 130.6 | 11.3 |
| 100 | 12 × 8 | 345 | 521 | 1 | 867 | 113.3 | 11.2 |
| 100 | 8 × 12 | 438 | 427 | 2 | 867 | 127.9 | 11.1 |
| 100 | 6 × 8 | 471 | 433 | 1 | 905 | 134.4 | 10.4 |
| 250 | 16 × 8 | 352 | 59 | 2 | 413 | 85.0 | 18.8 |
| 250 | 12 × 8 | 317 | 57 | 2 | 376 | 70.4 | 17.6 |
| 250 | 8 × 8 | 408 | 39 | 4 | 451 | 89.2 | 15.2 |
| 250 | 6 × 8 | 387 | 105 | 4 | 496 | 89.6 | 14.6 |
| 500 | 16 × 8 | 297 | 15 | 2 | 314 | 66.0 | 29.6 |
| 500 | 12 × 8 | 299 | 2 | 3 | 304 | 65.1 | 29.4 |
| 500 | 8 × 8 | 379 | 1 | 3 | 383 | 84.5 | 19.4 |
| 500 | 6 × 8 | 403 | 1 | 3 | 407 | 87.7 | 20.4 |

### How much audio changes?

Ordinary and similar give total seconds muted on each control set. Outside counts seconds muted beyond the annotated intervals on clips containing targets. Exposed counts seconds left audible after the first sound. Control edits count the intervals left after merging adjacent mutes on ordinary / similar speech. The formal limits use the number of triggers before merging.

| ms | Detector | Ordinary, s | Similar, s | Outside, s | Exposed, s | Control edits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Tuned 20 ms | 7.2 | 1.2 | 116.4 | 119.3 | 24 / 4 |
| 100 | 16 × 8 | 9.1 | 2.2 | 106.7 | 130.6 | 29 / 6 |
| 100 | 12 × 8 | 8.2 | 3.0 | 122.9 | 113.3 | 26 / 8 |
| 100 | 8 × 12 | 7.9 | 3.2 | 111.8 | 127.9 | 24 / 10 |
| 100 | 6 × 8 | 8.5 | 1.9 | 114.1 | 134.4 | 26 / 6 |
| 250 | Tuned 20 ms | 9.2 | 2.0 | 147.4 | 60.9 | 21 / 5 |
| 250 | 16 × 8 | 14.5 | 4.3 | 125.6 | 85.0 | 32 / 9 |
| 250 | 12 × 8 | 13.8 | 3.8 | 126.0 | 70.4 | 31 / 8 |
| 250 | 8 × 8 | 12.3 | 2.9 | 118.4 | 89.2 | 27 / 6 |
| 250 | 6 × 8 | 10.6 | 4.0 | 117.7 | 89.6 | 25 / 9 |
| 500 | Original + text | 16.7 | 7.7 | 330.1 | 34.0 | 26 / 13 |
| 500 | 16 × 8 | 24.7 | 5.0 | 263.5 | 66.0 | 36 / 7 |
| 500 | 12 × 8 | 23.6 | 5.8 | 256.5 | 65.1 | 34 / 8 |
| 500 | 8 × 8 | 14.5 | 5.0 | 231.2 | 84.5 | 21 / 7 |
| 500 | 6 × 8 | 14.4 | 6.0 | 212.8 | 87.7 | 22 / 9 |

### Words the earlier leader caught

Lost is the subset the earlier model covered in time. Below means the relevant score never crossed the chosen threshold in the matching window. Other includes a competing class, a trigger suppressed during the cooldown, or an alert already assigned to a nearby word. The last column counts all correct-class matches out of 938, including late or short ones. It bounds what perfect edit timing could achieve with the existing alerts.

| ms | Layers × pass | Lost | Below | Late | Short | Other | Match ceiling |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | 78 | 22 | 56 | 0 | 0 | 505 |
| 100 | 12 × 8 | 115 | 21 | 94 | 0 | 0 | 593 |
| 100 | 8 × 12 | 115 | 29 | 86 | 0 | 0 | 500 |
| 100 | 6 × 8 | 137 | 67 | 70 | 0 | 0 | 467 |
| 250 | 16 × 8 | 146 | 109 | 36 | 0 | 1 | 586 |
| 250 | 12 × 8 | 117 | 93 | 23 | 0 | 1 | 621 |
| 250 | 8 × 8 | 184 | 163 | 19 | 1 | 1 | 530 |
| 250 | 6 × 8 | 224 | 152 | 70 | 1 | 1 | 551 |
| 500 | 16 × 8 | 180 | 164 | 14 | 0 | 2 | 641 |
| 500 | 12 × 8 | 159 | 154 | 2 | 0 | 3 | 639 |
| 500 | 8 × 8 | 227 | 223 | 1 | 1 | 2 | 559 |
| 500 | 6 × 8 | 249 | 245 | 1 | 1 | 2 | 535 |

At 500 ms the original sound checks provided 726 direct and 15 confirmed timely catches. The transcript fallback contributed no additional timely catch on this benchmark. The last two columns show timely student additions and total catches.

| Layers × pass | Kept direct / 726 | Kept confirmed / 15 | New | Total |
| --- | ---: | ---: | ---: | ---: |
| 16 × 8 | 553 | 8 | 63 | 624 |
| 12 × 8 | 576 | 6 | 52 | 634 |
| 8 × 8 | 509 | 5 | 41 | 555 |
| 6 × 8 | 485 | 7 | 39 | 531 |

### Which classes cost alerts at 500 ms?

Each cell shows timely mutes, then ordinary / soundalike alerts for that class. Alert limits apply across all five classes. The two F forms share one class.

| Model | F (509) | S (295) | B (45) | A (11) | D (78) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 430 · 9/1 | 246 · 16/8 | 16 · 0/2 | 6 · 0/0 | 43 · 1/2 |
| 16 × 8 | 404 · 23/4 | 164 · 8/1 | 18 · 0/0 | 3 · 0/0 | 35 · 5/2 |
| 12 × 8 | 408 · 12/3 | 184 · 15/1 | 18 · 2/3 | 3 · 2/0 | 21 · 3/1 |
| 8 × 8 | 378 · 13/3 | 161 · 7/3 | 7 · 1/0 | 1 · 0/0 | 8 · 0/1 |
| 6 × 8 | 381 · 9/2 | 131 · 12/5 | 6 · 1/1 | 2 · 0/0 | 11 · 0/1 |

### Net catches by word

Counts in parentheses are denominators. The two F forms share a detector class. Rare terms have little support.

| ms | Layers × pass | F…ing (317) | F… (192) | S… (295) | D… (78) | B… (45) | A… (11) | Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | -4 | -7 | -25 | +3 | +1 | +0 | -32 |
| 100 | 12 × 8 | -6 | +0 | -76 | -2 | +0 | -1 | -85 |
| 100 | 8 × 12 | -8 | +2 | -76 | -2 | +0 | -1 | -85 |
| 100 | 6 × 8 | -22 | -18 | -83 | +1 | +0 | -1 | -123 |
| 250 | 16 × 8 | -14 | -4 | -64 | +11 | -3 | -3 | -77 |
| 250 | 12 × 8 | +4 | +0 | -45 | +0 | +2 | -1 | -40 |
| 250 | 8 × 8 | +5 | -3 | -108 | -4 | -2 | -3 | -115 |
| 250 | 6 × 8 | -51 | -30 | -63 | -7 | -5 | -4 | -160 |
| 500 | 16 × 8 | -21 | -5 | -82 | -8 | +2 | -3 | -117 |
| 500 | 12 × 8 | -10 | -12 | -62 | -22 | +2 | -3 | -107 |
| 500 | 8 × 8 | -30 | -22 | -85 | -35 | -9 | -5 | -186 |
| 500 | 6 × 8 | -25 | -24 | -115 | -32 | -10 | -4 | -210 |

## One file for all delays

Each cell shows timely catches and both control counts. ↑ marks a failed control. ★ is the single checkpoint with the highest total development utility across delays. The half files store the six-layer classifier at half precision. Unselected checkpoints and half variants are diagnostics.

| Checkpoint | MB | 100 ms | 250 ms | 500 ms | All limits | Smaller at all delays |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d06-e08-half | 98.4 | 33 · 26 / 6 ↑ | 442 · 25 / 9 ↑ | 531 · 22 / 9 | over | yes |
| d06-e12-half | 98.4 | 55 · 24 / 8 ↑ | 399 · 29 / 9 ↑ | 466 · 28 / 9 ↑ | over | yes |
| d06-e08 | 102.4 | 33 · 26 / 6 ↑ | 442 · 25 / 9 ↑ | 531 · 22 / 9 | over | yes |
| d06-e12 | 102.4 | 55 · 24 / 8 ↑ | 399 · 29 / 9 ↑ | 466 · 28 / 9 ↑ | over | yes |
| d08-e08 | 130.8 | 40 · 16 / 5 ↑ | 487 · 27 / 6 ↑ | 555 · 21 / 7 | over | yes |
| d08-e12 | 130.8 | 71 · 24 / 10 ↑ | 445 · 26 / 12 ↑ | 530 · 24 / 10 | over | yes |
| d12-e08 | 187.6 | 71 · 26 / 8 ↑ | 562 · 31 / 8 ↑ | 634 · 34 / 8 ↑ | over | yes |
| d12-e12 | 187.6 | 89 · 29 / 5 ↑ | 476 · 39 / 9 ↑ | 571 · 41 / 7 ↑ | over | yes |
| d16-e08 ★ | 244.4 | 124 · 29 / 6 ↑ | 525 · 32 / 9 ↑ | 624 · 36 / 7 ↑ | over | yes |
| d16-e12 | 244.4 | 64 · 26 / 3 ↑ | 503 · 43 / 8 ↑ | 564 · 42 / 8 ↑ | over | yes |

## Alternate alert settings

Each sensitivity uses a separate, predeclared development budget. No test result can change the primary choice.

### Stricter

| ms | Layers × pass | MB | In time | Rate | Whole | Untouched | Alerts | Extra | Net | Limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | 244.4 | 62 | 6.6% | 0 | 471 | 15 / 5 | 11 | -94 | over |
| 100 | 12 × 8 | 187.6 | 55 | 5.9% | 1 | 407 | 23 / 6 | 11 | -101 | over |
| 100 | 8 × 12 | 130.8 | 56 | 6.0% | 0 | 509 | 18 / 5 | 12 | -100 | over |
| 100 | 6 × 8 | 102.4 | 18 | 1.9% | 1 | 506 | 12 / 4 | 9 | -138 | within |
| 250 | 16 × 8 | 244.4 | 473 | 50.4% | 231 | 409 | 21 / 5 | 13 | -129 | within |
| 250 | 12 × 8 | 187.6 | 527 | 56.2% | 227 | 340 | 27 / 4 | 15 | -75 | over |
| 250 | 8 × 8 | 130.8 | 419 | 44.7% | 153 | 472 | 17 / 4 | 11 | -183 | within |
| 250 | 6 × 8 | 102.4 | 423 | 45.1% | 127 | 453 | 12 / 5 | 11 | -179 | within |
| 500 | 16 × 8 | 244.4 | 553 | 59.0% | 512 | 363 | 22 / 6 | 12 | -188 | within |
| 500 | 12 × 8 | 187.6 | 587 | 62.6% | 574 | 333 | 24 / 4 | 14 | -154 | within |
| 500 | 8 × 12 | 130.8 | 475 | 50.6% | 471 | 457 | 13 / 5 | 12 | -266 | within |
| 500 | 6 × 8 | 102.4 | 460 | 49.0% | 457 | 473 | 13 / 5 | 7 | -281 | within |

### Most restrictive

| ms | Layers × pass | MB | In time | Rate | Whole | Untouched | Alerts | Extra | Net | Limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | 244.4 | 11 | 1.2% | 0 | 558 | 8 / 2 | 6 | -145 | within |
| 100 | 12 × 8 | 187.6 | 3 | 0.3% | 0 | 665 | 4 / 1 | 2 | -153 | within |
| 100 | 8 × 8 | 130.8 | 14 | 1.5% | 1 | 591 | 6 / 2 | 8 | -142 | within |
| 100 | 6 × 12 | 102.4 | 31 | 3.3% | 1 | 803 | 8 / 4 | 5 | -125 | within |
| 250 | 16 × 8 | 244.4 | 398 | 42.4% | 155 | 444 | 13 / 3 | 10 | -204 | within |
| 250 | 12 × 8 | 187.6 | 402 | 42.9% | 119 | 460 | 14 / 3 | 8 | -200 | within |
| 250 | 8 × 8 | 130.8 | 373 | 39.8% | 132 | 516 | 15 / 4 | 8 | -229 | within |
| 250 | 6 × 8 | 102.4 | 370 | 39.4% | 92 | 505 | 12 / 3 | 8 | -232 | within |
| 500 | 16 × 8 | 244.4 | 494 | 52.7% | 490 | 438 | 14 / 3 | 10 | -247 | within |
| 500 | 12 × 8 | 187.6 | 548 | 58.4% | 545 | 382 | 16 / 2 | 11 | -193 | within |
| 500 | 8 × 8 | 130.8 | 452 | 48.2% | 451 | 480 | 13 / 3 | 10 | -289 | within |
| 500 | 6 × 8 | 102.4 | 458 | 48.8% | 453 | 475 | 12 / 4 | 10 | -283 | within |

### Smaller classifier file on six layers

| ms | Layers × pass | MB | In time | Rate | Whole | Untouched | Alerts | Extra | Net | Limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 6 × 8 | 98.4 | 33 | 3.5% | 0 | 490 | 26 / 6 | 12 | -123 | over |
| 250 | 6 × 8 | 98.4 | 442 | 47.1% | 171 | 386 | 25 / 9 | 12 | -160 | over |
| 500 | 6 × 8 | 98.4 | 531 | 56.6% | 526 | 400 | 22 / 9 | 12 | -210 | within |

Changed triggers and edited spans are counts of clips that differ between the two files. Changed outcomes are words that gained or lost timely coverage. Both files use the same thresholds.

| ms | Checkpoint | Trigger changes | Edit changes | Word changes | Standard alerts | Smaller alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | d06-e08 | 0 | 0 | 0 | 26 / 6 | 26 / 6 |
| 250 | d06-e08 | 0 | 1 | 0 | 25 / 9 | 25 / 9 |
| 500 | d06-e08 | 4 | 5 | 0 | 22 / 9 | 22 / 9 |

We also replayed the smaller file on the additional recordings after seeing the main six-layer results. Counts below use advance podcast edits. Four coverage columns are combined as known / other / interview / continuous. Alerts are ordinary / soundalike / continuous. Stream drift counts word outcomes changed by one-step processing versus batched inference on 99 short podcast targets for that file.

| ms | File | Timely | Extra alerts | Stream drift |
| --- | ---: | ---: | ---: | ---: |
| 100 | d06-e08 | 0 / 5 / 1 / 0 | 7 / 5 / 24 | 0 |
| 100 | d06-e08-half | 0 / 5 / 1 / 0 | 7 / 5 / 24 | 0 |
| 250 | d06-e08 | 13 / 50 / 16 / 6 | 11 / 6 / 33 | 0 |
| 250 | d06-e08-half | 13 / 50 / 16 / 6 | 11 / 6 / 34 | 0 |
| 500 | d06-e08 | 13 / 51 / 17 / 9 | 9 / 5 / 29 | 1 |
| 500 | d06-e08-half | 13 / 51 / 17 / 9 | 9 / 5 / 29 | 1 |

## Processing-time sensitivity

Archived uses the historical processing times. 16 / 8 charges 16 ms every fourth update and 8 ms elsewhere. The common comparison charges all systems 8 ms. The podcast clock assumes precomputed edits and keeps each app editor’s reserve. Archived timing determines the headline result.

| ms | Model | Archived | 16 / 8 | 8 for all | Podcast |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 | Tuned 20 ms | 156 | 156 | 161 | 173 |
| 100 | 16 × 8 | 124 | 124 | 136 | 152 |
| 100 | 12 × 8 | 71 | 71 | 87 | 119 |
| 100 | 8 × 12 | 71 | 71 | 81 | 107 |
| 100 | 6 × 8 | 33 | 33 | 37 | 56 |
| 250 | Tuned 20 ms | 602 | 602 | 607 | 610 |
| 250 | 16 × 8 | 525 | 525 | 526 | 527 |
| 250 | 12 × 8 | 562 | 562 | 564 | 571 |
| 250 | 8 × 8 | 487 | 487 | 488 | 492 |
| 250 | 6 × 8 | 442 | 442 | 451 | 465 |
| 500 | Original + text | 741 | — | 743 | 755 |
| 500 | 16 × 8 | 624 | 624 | 624 | 628 |
| 500 | 12 × 8 | 634 | 634 | 634 | 634 |
| 500 | 8 × 8 | 555 | 555 | 555 | 555 |
| 500 | 6 × 8 | 531 | 531 | 531 | 531 |

### Warm streaming speed on this Mac

The 51-second mix has three seconds of trailing silence plus rounding. Each of 2,700 measured steps includes the waveform front end, cached encoder, classifier and three gates. Playback is 20 ms divided by mean active time. Queue p95 includes previous unfinished work. Pauses and initialization are excluded from timing. Peak memory comes from MLX in each separate process, including model setup. It omits the rest of the process. Teacher is the full Tuned 20 ms model. These timings do not measure iPhone, battery or the Original text path.

| Checkpoint | Playback | Mean ms | p95 ms | Full p95 | Light p95 | Over 20 ms | Queue p95 | MLX peak MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| d06-e08-half | 5.72× | 3.49 | 6.23 | 6.93 | 4.04 | 0 | 6.23 | 223.5 |
| d06-e08 | 5.76× | 3.47 | 6.27 | 7.09 | 4.08 | 5 | 6.32 | 223.4 |
| d06-e12-half | 5.10× | 3.92 | 6.85 | 7.89 | 5.05 | 5 | 6.86 | 223.5 |
| d06-e12 | 5.47× | 3.66 | 6.65 | 7.43 | 4.81 | 2 | 6.65 | 223.4 |
| d08-e08 | 5.42× | 3.69 | 6.56 | 8.29 | 4.37 | 1 | 6.57 | 262.4 |
| d08-e12 | 5.37× | 3.72 | 6.54 | 7.91 | 4.42 | 0 | 6.54 | 269.4 |
| d12-e08 | 4.98× | 4.02 | 7.69 | 8.18 | 3.93 | 0 | 7.69 | 356.1 |
| d16-e08 | 4.30× | 4.65 | 9.17 | 9.62 | 4.64 | 1 | 9.17 | 454.3 |
| teacher | 2.76× | 7.24 | 13.45 | 14.97 | 6.15 | 6 | 13.49 | 1629.9 |

### Speed on the previous phone study’s Mac playlist

A [second timing check](DEPTH_RUNTIME.md) uses the same 91 short clips as the earlier tests. Each E13 process streams one 20 ms packet at a time through all three primary gates. Each has 25,216 updates including trailing silence. Speed divides the unpadded 431.42 seconds by active computation. Max delay includes any queue at a simulated 20 ms arrival rate with state reset between clips. Alert changes count clips with any change in class or time against the prior student streaming check at 100 / 250 / 500 ms, in that order.

| MLX model | Active s | Playback | p50 ms | p95 ms | p99 ms | Over 20 ms | Max delay ms | Alert changes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| teacher | 194.78 | 2.21× | 5.77 | 13.92 | 16.15 | 102 | 241.13 | — |
| d16-e08 | 129.93 | 3.32× | 4.33 | 9.43 | 12.10 | 23 | 106.54 | 0 / 0 / 0 |
| d12-e08 | 118.53 | 3.64× | 3.83 | 9.06 | 11.43 | 57 | 415.34 | 0 / 0 / 0 |
| d08-e08 | 105.47 | 4.09× | 3.59 | 7.64 | 9.34 | 23 | 101.84 | 0 / 0 / 0 |
| d08-e12 | 110.00 | 3.92× | 3.77 | 7.94 | 9.74 | 24 | 145.51 | 0 / 0 / 0 |
| d06-e08 | 101.57 | 4.25× | 3.45 | 7.11 | 9.49 | 40 | 178.30 | 0 / 0 / 0 |
| d06-e08-half | 104.06 | 4.15× | 3.56 | 7.34 | 10.51 | 39 | 179.14 | 0 / 0 / 0 |

### Did the observed queue change any mutes?

After seeing occasional long updates, we applied the recorded packet costs to the prior streaming alerts and saved extension evidence. The measured run delivered exactly the same student alert classes and times. We simulated arrivals 20 ms apart, reset each clip, kept the 20 ms reserve and used the 10 ms edit grid. Both columns score the same 99 podcast words. The fixed column charges 8 ms. Max alert wait includes earlier pending work. Edited clips have any change in the mute intervals. This is a post hoc timing check on one Mac run, separate from the 938-word test.

| ms | File | Alerts | Max alert wait, ms | Over 10 ms | Edited clips | Fixed | Measured | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | d06-e08 | 53 | 45.97 | 1 | 1 | 3 | 3 | 0 | 0 |
| 100 | d06-e08-half | 53 | 23.46 | 1 | 1 | 3 | 3 | 0 | 0 |
| 100 | d08-e12 | 63 | 16.51 | 2 | 2 | 7 | 7 | 0 | 0 |
| 100 | d12-e08 | 64 | 11.45 | 2 | 2 | 6 | 6 | 0 | 0 |
| 100 | d16-e08 | 60 | 56.14 | 4 | 3 | 10 | 9 | 0 | 1 |
| 250 | d06-e08 | 67 | 45.97 | 1 | 1 | 61 | 61 | 0 | 0 |
| 250 | d06-e08-half | 67 | 23.46 | 3 | 3 | 61 | 61 | 0 | 0 |
| 250 | d08-e08 | 64 | 8.47 | 0 | 0 | 60 | 60 | 0 | 0 |
| 250 | d12-e08 | 70 | 11.45 | 2 | 2 | 67 | 67 | 0 | 0 |
| 250 | d16-e08 | 72 | 11.35 | 2 | 2 | 66 | 66 | 0 | 0 |
| 500 | d06-e08 | 65 | 45.97 | 1 | 1 | 65 | 65 | 0 | 0 |
| 500 | d06-e08-half | 65 | 23.46 | 4 | 4 | 65 | 65 | 0 | 0 |
| 500 | d08-e08 | 66 | 8.23 | 0 | 0 | 66 | 66 | 0 | 0 |
| 500 | d12-e08 | 70 | 11.88 | 3 | 3 | 69 | 69 | 0 | 0 |
| 500 | d16-e08 | 78 | 13.80 | 6 | 6 | 75 | 75 | 0 | 0 |

These [archived measurements](PHONE_VALIDATION.md#which-options-run-on-the-phone) used the same 91 clips. The Swift player processes 80 ms blocks and pads the last block differently. Each earlier MLX test ran the 500 ms gate alone. The older Earlybird was profiled during a separate concurrent replay. These are end-to-end implementation comparisons through the decision, with no adjustment for changing device load.

| Prior implementation | Engine | Packet ms | Packets | Active s | Playback |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | Swift | 80 | 6154 | 61.10 | 7.06× |
| Tuned 20 ms | Swift | 80 | 6154 | 89.62 | 4.81× |
| Earlybird | MLX | 80 | 6304 | 25.83 | 16.70× |
| Earlybird E02 | MLX | 20 | 25216 | 95.14 | 4.53× |

## Checks on additional speech

Each of the first four counts is timely coverage with the first sound allowed. The next three count unmatched alerts on 5.95 h of ordinary speech, 1.08 h of soundalikes and 8.92 h of continuous conversation. The final two columns give extra alerts and seconds removed outside marked words per hour on the continuous recordings. Several alerts can merge into one edit. A missing label, repeated alert or silence can look like a false positive.

### Podcast edits prepared in advance

| ms | Model | Known / 22 | Other / 77 | Interview / 41 | Long / 22 | Ord. | Similar | Long extra | Extra / h | Outside s/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Tuned 20 ms | 7 | 11 | 6 | 2 | 9 | 3 | 20 | 2.24 | 1.06 |
| 100 | 16 × 8 | 3 | 9 | 3 | 3 | 8 | 3 | 35 | 3.92 | 1.62 |
| 100 | 12 × 8 | 1 | 12 | 2 | 3 | 9 | 4 | 46 | 5.16 | 2.38 |
| 100 | 8 × 12 | 1 | 12 | 1 | 1 | 15 | 2 | 18 | 2.02 | 1.13 |
| 100 | 6 × 8 | 0 | 5 | 1 | 0 | 7 | 5 | 24 | 2.69 | 1.35 |
| 250 | Tuned 20 ms | 16 | 59 | 26 | 12 | 10 | 3 | 34 | 3.81 | 2.24 |
| 250 | 16 × 8 | 16 | 51 | 19 | 9 | 10 | 7 | 37 | 4.15 | 2.24 |
| 250 | 12 × 8 | 15 | 52 | 21 | 12 | 11 | 5 | 57 | 6.39 | 3.51 |
| 250 | 8 × 8 | 12 | 48 | 17 | 9 | 10 | 4 | 27 | 3.03 | 1.75 |
| 250 | 6 × 8 | 13 | 50 | 16 | 6 | 11 | 6 | 33 | 3.70 | 2.07 |
| 500 | Original + text | 20 | 64 | 30 | 11 | 11 | 11 | 56 | 6.28 | 5.10 |
| 500 | 16 × 8 | 19 | 57 | 23 | 11 | 10 | 4 | 33 | 3.70 | 3.25 |
| 500 | 12 × 8 | 15 | 54 | 24 | 11 | 13 | 3 | 49 | 5.49 | 4.65 |
| 500 | 8 × 8 | 16 | 50 | 15 | 10 | 10 | 2 | 29 | 3.25 | 2.87 |
| 500 | 6 × 8 | 13 | 51 | 17 | 9 | 9 | 5 | 29 | 3.25 | 2.81 |

### Common 8 ms compute charge

| ms | Model | Known / 22 | Other / 77 | Interview / 41 | Long / 22 | Ord. | Similar | Long extra | Extra / h | Outside s/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Tuned 20 ms | 7 | 9 | 5 | 1 | 9 | 3 | 20 | 2.24 | 1.03 |
| 100 | 16 × 8 | 3 | 7 | 3 | 3 | 8 | 3 | 35 | 3.92 | 1.58 |
| 100 | 12 × 8 | 1 | 5 | 2 | 2 | 9 | 4 | 46 | 5.16 | 2.30 |
| 100 | 8 × 12 | 1 | 6 | 1 | 1 | 15 | 2 | 18 | 2.02 | 1.09 |
| 100 | 6 × 8 | 0 | 3 | 1 | 0 | 7 | 5 | 24 | 2.69 | 1.32 |
| 250 | Tuned 20 ms | 16 | 58 | 26 | 12 | 10 | 3 | 34 | 3.81 | 2.20 |
| 250 | 16 × 8 | 16 | 50 | 19 | 9 | 10 | 7 | 37 | 4.15 | 2.20 |
| 250 | 12 × 8 | 15 | 52 | 21 | 12 | 11 | 5 | 57 | 6.39 | 3.44 |
| 250 | 8 × 8 | 12 | 48 | 15 | 9 | 10 | 4 | 27 | 3.03 | 1.72 |
| 250 | 6 × 8 | 13 | 48 | 16 | 6 | 11 | 6 | 33 | 3.70 | 2.03 |
| 500 | Original + text | 20 | 62 | 30 | 11 | 11 | 11 | 56 | 6.28 | 4.88 |
| 500 | 16 × 8 | 19 | 56 | 23 | 11 | 10 | 4 | 33 | 3.70 | 3.20 |
| 500 | 12 × 8 | 15 | 54 | 24 | 11 | 13 | 3 | 49 | 5.49 | 4.59 |
| 500 | 8 × 8 | 16 | 50 | 15 | 10 | 10 | 2 | 29 | 3.25 | 2.83 |
| 500 | 6 × 8 | 13 | 51 | 17 | 9 | 9 | 5 | 29 | 3.25 | 2.77 |

### Did the lower alert counts repeat?

Only standard 4-bit settings inside both historical limits are listed here. New alerts compare ordinary / soundalike counts on the separate 5.95 / 1.08 hours, using advance podcast edits. The last column tests them against the earlier model on those recordings. Long extra uses the 8.92 hours of conversations and has no pass threshold. In time remains the original 938-word test result. We included each checkpoint selected for a primary setting, then the additional six-layer checkpoint used for one most restrictive rule.

| ms | Detector | Setting | In time | Main alerts | New alerts | Long extra | Both new limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Tuned 20 ms | Prior | 156 | 24 / 4 | 9 / 3 | 20 | Limits |
| 100 | 6 × 8 | Stricter | 18 | 12 / 4 | 5 / 4 | 18 | No |
| 100 | 16 × 8 | Most restrictive | 11 | 8 / 2 | 1 / 1 | 7 | Yes |
| 100 | 12 × 8 | Most restrictive | 3 | 4 / 1 | 1 / 0 | 4 | Yes |
| 100 | 8 × 8 | Most restrictive | 14 | 6 / 2 | 3 / 1 | 6 | Yes |
| 100 | 6 × 12 | Most restrictive | 31 | 8 / 4 | 7 / 1 | 7 | Yes |
| 250 | Tuned 20 ms | Prior | 602 | 21 / 5 | 10 / 3 | 34 | Limits |
| 250 | 16 × 8 | Stricter | 473 | 21 / 5 | 7 / 3 | 23 | Yes |
| 250 | 8 × 8 | Stricter | 419 | 17 / 4 | 5 / 2 | 10 | Yes |
| 250 | 6 × 8 | Stricter | 423 | 12 / 5 | 6 / 4 | 19 | No |
| 250 | 16 × 8 | Most restrictive | 398 | 13 / 3 | 4 / 1 | 15 | Yes |
| 250 | 12 × 8 | Most restrictive | 402 | 14 / 3 | 4 / 1 | 24 | Yes |
| 250 | 8 × 8 | Most restrictive | 373 | 15 / 4 | 4 / 1 | 8 | Yes |
| 250 | 6 × 8 | Most restrictive | 370 | 12 / 3 | 4 / 4 | 10 | No |
| 500 | Original + text | Prior | 741 | 26 / 13 | 11 / 11 | 56 | Limits |
| 500 | 8 × 8 | Main | 555 | 21 / 7 | 10 / 2 | 29 | Yes |
| 500 | 6 × 8 | Main | 531 | 22 / 9 | 9 / 5 | 29 | Yes |
| 500 | 16 × 8 | Stricter | 553 | 22 / 6 | 5 / 1 | 22 | Yes |
| 500 | 12 × 8 | Stricter | 587 | 24 / 4 | 8 / 2 | 43 | Yes |
| 500 | 8 × 12 | Stricter | 475 | 13 / 5 | 10 / 3 | 13 | Yes |
| 500 | 6 × 8 | Stricter | 460 | 13 / 5 | 5 / 3 | 14 | Yes |
| 500 | 16 × 8 | Most restrictive | 494 | 14 / 3 | 4 / 1 | 15 | Yes |
| 500 | 12 × 8 | Most restrictive | 548 | 16 / 2 | 4 / 1 | 37 | Yes |
| 500 | 8 × 8 | Most restrictive | 452 | 13 / 3 | 4 / 1 | 13 | Yes |
| 500 | 6 × 8 | Most restrictive | 458 | 12 / 4 | 4 / 5 | 18 | Yes |

### One file and one alert setting on both sets

Each cell gives the main timely count, main control alerts and separate control alerts, in that order. Both pairs use ordinary / similar. ↑ marks any limit exceeded on either set. Each row keeps one checkpoint and one sensitivity across delays. The cutoffs differ by delay. Guard means most restrictive. This includes discarded checkpoints for comparison. Choosing one now would need a new test.

| File | Rule | 100 ms | 250 ms | 500 ms | All limits |
| --- | ---: | ---: | ---: | ---: | ---: |
| d06-e08 | primary | 33 · 26 / 6 · 7 / 5 ↑ | 442 · 25 / 9 · 11 / 6 ↑ | 531 · 22 / 9 · 9 / 5 | no |
| d06-e08 | strict | 18 · 12 / 4 · 5 / 4 ↑ | 423 · 12 / 5 · 6 / 4 ↑ | 460 · 13 / 5 · 5 / 3 | no |
| d06-e08 | guard | 8 · 3 / 1 · 3 / 0 | 370 · 12 / 3 · 4 / 4 ↑ | 458 · 12 / 4 · 4 / 5 | no |
| d06-e08-half | primary | 33 · 26 / 6 · 7 / 5 ↑ | 442 · 25 / 9 · 11 / 6 ↑ | 531 · 22 / 9 · 9 / 5 | no |
| d06-e08-half | strict | 18 · 12 / 4 · 5 / 4 ↑ | 423 · 12 / 5 · 6 / 4 ↑ | 460 · 13 / 5 · 5 / 3 | no |
| d06-e08-half | guard | 8 · 3 / 1 · 3 / 0 | 370 · 12 / 3 · 4 / 4 ↑ | 458 · 12 / 4 · 4 / 5 | no |
| d06-e12 | primary | 55 · 24 / 8 · 9 / 8 ↑ | 399 · 29 / 9 · 11 / 9 ↑ | 466 · 28 / 9 · 11 / 8 ↑ | no |
| d06-e12 | strict | 28 · 14 / 4 · 6 / 3 | 324 · 17 / 5 · 8 / 4 ↑ | 408 · 17 / 5 · 8 / 4 | no |
| d06-e12 | guard | 31 · 8 / 4 · 7 / 1 | 235 · 8 / 3 · 3 / 2 | 378 · 15 / 4 · 6 / 2 | yes |
| d06-e12-half | primary | 55 · 24 / 8 · 9 / 8 ↑ | 399 · 29 / 9 · 11 / 9 ↑ | 466 · 28 / 9 · 11 / 8 ↑ | no |
| d06-e12-half | strict | 28 · 14 / 5 · 6 / 3 ↑ | 324 · 17 / 5 · 8 / 4 ↑ | 408 · 17 / 5 · 8 / 4 | no |
| d06-e12-half | guard | 31 · 8 / 4 · 7 / 1 | 236 · 8 / 3 · 3 / 2 | 379 · 15 / 4 · 6 / 2 | yes |
| d08-e08 | primary | 40 · 16 / 5 · 5 / 2 ↑ | 487 · 27 / 6 · 10 / 4 ↑ | 555 · 21 / 7 · 10 / 2 | no |
| d08-e08 | strict | 18 · 10 / 2 · 4 / 2 | 419 · 17 / 4 · 5 / 2 | 468 · 17 / 4 · 5 / 2 | yes |
| d08-e08 | guard | 14 · 6 / 2 · 3 / 1 | 373 · 15 / 4 · 4 / 1 | 452 · 13 / 3 · 4 / 1 | yes |
| d08-e12 | primary | 71 · 24 / 10 · 15 / 2 ↑ | 445 · 26 / 12 · 15 / 2 ↑ | 530 · 24 / 10 · 12 / 3 ↑ | no |
| d08-e12 | strict | 56 · 18 / 5 · 6 / 2 ↑ | 409 · 19 / 8 · 12 / 2 ↑ | 475 · 13 / 5 · 10 / 3 | no |
| d08-e12 | guard | 29 · 9 / 3 · 3 / 2 | 326 · 12 / 4 · 7 / 2 | 426 · 11 / 5 · 7 / 2 | yes |
| d12-e08 | primary | 71 · 26 / 8 · 9 / 4 ↑ | 562 · 31 / 8 · 11 / 5 ↑ | 634 · 34 / 8 · 13 / 3 ↑ | no |
| d12-e08 | strict | 55 · 23 / 6 · 5 / 2 ↑ | 527 · 27 / 4 · 8 / 2 ↑ | 587 · 24 / 4 · 8 / 2 | no |
| d12-e08 | guard | 3 · 4 / 1 · 1 / 0 | 402 · 14 / 3 · 4 / 1 | 548 · 16 / 2 · 4 / 1 | yes |
| d16-e08 | primary | 124 · 29 / 6 · 8 / 3 ↑ | 525 · 32 / 9 · 10 / 7 ↑ | 624 · 36 / 7 · 10 / 4 ↑ | no |
| d16-e08 | strict | 62 · 15 / 5 · 5 / 1 ↑ | 473 · 21 / 5 · 7 / 3 | 553 · 22 / 6 · 5 / 1 | no |
| d16-e08 | guard | 11 · 8 / 2 · 1 / 1 | 398 · 13 / 3 · 4 / 1 | 494 · 14 / 3 · 4 / 1 | yes |

### Additional control counts and uncertainty

The comparison column requires both counts on the separate control speech to stay at or below the corresponding prior model. The other columns are paired 95% intervals for changes in extra alerts per hour with groups resampled. A value above zero means more alerts. Only four speaker groupings occur on the uninterrupted sample.

| ms | Model | Both counts within | Ordinary | Similar | Long |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | yes | -1.0 to +0.7 | -3.4 to +3.9 | -0.2 to +3.5 |
| 100 | 12 × 8 | no | -1.3 to +1.4 | -3.3 to +6.8 | -0.3 to +5.9 |
| 100 | 8 × 12 | no | -0.2 to +2.5 | -4.0 to +2.2 | -1.0 to +0.2 |
| 100 | 6 × 8 | no | -1.4 to +0.7 | -2.0 to +6.9 | -0.7 to +1.6 |
| 250 | 16 × 8 | no | -1.1 to +1.2 | +0.8 to +8.1 | -2.2 to +2.4 |
| 250 | 12 × 8 | no | -1.3 to +1.7 | -2.6 to +8.0 | -0.4 to +5.2 |
| 250 | 8 × 8 | no | -1.5 to +1.5 | -3.1 to +6.7 | -3.1 to +0.3 |
| 250 | 6 × 8 | no | -1.1 to +1.5 | -1.1 to +8.8 | -1.0 to +1.0 |
| 500 | 16 × 8 | yes | -1.4 to +1.0 | -13.6 to +0.8 | -7.8 to +0.0 |
| 500 | 12 × 8 | no | -1.0 to +1.7 | -15.5 to +0.0 | -3.7 to +1.7 |
| 500 | 8 × 8 | yes | -1.4 to +1.0 | -16.2 to -1.0 | -8.5 to -0.3 |
| 500 | 6 × 8 | yes | -1.6 to +0.9 | -13.4 to +3.7 | -6.5 to -1.3 |

### Timing sensitivity

Start each podcast clip with 0, 20, 40 or 60 ms of silence. Counts go in that order. Arrows compare primary and alternate alignments for interviews and conversations. Each offset is a replay of the same words. The other podcast set lacks reliable speaker grouping.

| ms | Model | Known offsets | Other offsets | Interview | Long |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 | Tuned 20 ms | 7 / 6 / 5 / 7 | 11 / 13 / 11 / 11 | 6 → 4 | 2 → 2 |
| 100 | 16 × 8 | 3 / 2 / 2 / 2 | 9 / 12 / 9 / 9 | 3 → 3 | 3 → 3 |
| 100 | 12 × 8 | 1 / 4 / 3 / 3 | 12 / 14 / 15 / 14 | 2 → 2 | 3 → 2 |
| 100 | 8 × 12 | 1 / 1 / 2 / 2 | 12 / 11 / 10 / 9 | 1 → 1 | 1 → 1 |
| 100 | 6 × 8 | 0 / 0 / 1 / 1 | 5 / 5 / 7 / 5 | 1 → 1 | 0 → 0 |
| 250 | Tuned 20 ms | 16 / 16 / 15 / 15 | 59 / 57 / 57 / 58 | 26 → 26 | 12 → 11 |
| 250 | 16 × 8 | 16 / 16 / 15 / 14 | 51 / 46 / 51 / 49 | 19 → 19 | 9 → 9 |
| 250 | 12 × 8 | 15 / 14 / 13 / 14 | 52 / 51 / 51 / 52 | 21 → 22 | 12 → 11 |
| 250 | 8 × 8 | 12 / 12 / 12 / 11 | 48 / 47 / 47 / 46 | 17 → 16 | 9 → 8 |
| 250 | 6 × 8 | 13 / 12 / 12 / 12 | 50 / 49 / 48 / 48 | 16 → 16 | 6 → 5 |
| 500 | Original + text | 20 / 20 / 21 / 21 | 64 / 67 / 62 / 62 | 30 → 30 | 11 → 11 |
| 500 | 16 × 8 | 19 / 17 / 17 / 16 | 57 / 55 / 55 / 53 | 23 → 23 | 11 → 10 |
| 500 | 12 × 8 | 15 / 16 / 15 / 15 | 54 / 52 / 51 / 56 | 24 → 24 | 11 → 11 |
| 500 | 8 × 8 | 16 / 17 / 16 / 15 | 50 / 52 / 50 / 52 | 15 → 15 | 10 → 10 |
| 500 | 6 × 8 | 13 / 14 / 14 / 13 | 51 / 49 / 52 / 52 | 17 → 17 | 9 → 8 |

### Batched scoring versus 20 ms streaming

Every student receives the same 91 nominal short podcast clips twice. Counts of changed alert sequences and edit intervals are by clip. Changed outcomes are by word out of 99. Differences can arise from the order of operations in low precision. The podcast editor is held constant.

| ms | Model | Alert changes | Edit changes | Word changes | Batch | Stream |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | 0 | 0 | 0 | 12 | 12 |
| 100 | 12 × 8 | 0 | 0 | 0 | 13 | 13 |
| 100 | 8 × 12 | 1 | 1 | 0 | 13 | 13 |
| 100 | 6 × 8 | 0 | 0 | 0 | 5 | 5 |
| 250 | 16 × 8 | 1 | 1 | 0 | 67 | 67 |
| 250 | 12 × 8 | 1 | 1 | 0 | 67 | 67 |
| 250 | 8 × 8 | 0 | 0 | 0 | 60 | 60 |
| 250 | 6 × 8 | 1 | 1 | 0 | 63 | 63 |
| 500 | 16 × 8 | 0 | 0 | 0 | 76 | 76 |
| 500 | 12 × 8 | 0 | 0 | 0 | 69 | 69 |
| 500 | 8 × 8 | 0 | 0 | 0 | 66 | 66 |
| 500 | 6 × 8 | 1 | 1 | 1 | 64 | 65 |

### What changed at the decision boundary?

For each changed alert sequence, these are the winning scores at the first disagreement. The trigger column measures time from the start of the clip. A larger score means stronger evidence. These scores are internal model values, not probabilities. The extra replay reproduced both saved alert lists. This check includes the additional checkpoint and smaller classifier file used in the speed measurements even for delays where they were not the main choice.

| Checkpoint | ms | Clip | Trigger ms | Class | Cutoff | Batch (class) | Stream (class) | Fired |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| d16-e08 | 250 | held 7 | 2660 | 2 | 5.72654 | 5.75110 (2) | 5.71540 (2) | Batch |
| d12-e08 | 250 | held 8 | 2960 | 1 | 5.25351 | 5.25582 (1) | 5.25027 (1) | Batch |
| d08-e12 | 500 | other 11 | 3200 | 2 | 5.64261 | 5.65409 (2) | 5.64206 (2) | Batch |
| d08-e12 | 100 | other 32 | 5000 | 3 | 5.80197 | 5.78341 (3) | 5.81451 (3) | Stream |
| d06-e08 | 500 | held 6 | 6760 | 1 | 5.89384 | 5.89380 (1) | 5.89604 (1) | Stream |
| d06-e08 | 250 | other 39 | 1580 | 1 | 5.78532 | 5.78892 (1) | 5.78516 (1) | Batch |
| d06-e08-half | 500 | held 6 | 6760 | 1 | 5.89384 | 5.89359 (1) | 5.89583 (1) | Stream |

## Separating weight precision from depth

These are secondary comparisons. The first keeps the original 4-bit choices and replays the same checkpoints with FP16 encoder weights. A changed clip has a different sequence of alert classes or times. A cutoff chosen for one precision can perform poorly at the other.

| ms | Model | 4-bit | FP16 | Net | 4-bit alerts | FP16 alerts | Changed clips |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | d16-e08 | 124 | 132 | +8 | 29 / 6 | 30 / 6 | 262 |
| 100 | d12-e08 | 71 | 71 | +0 | 26 / 8 | 31 / 6 | 262 |
| 100 | d08-e12 | 71 | 72 | +1 | 24 / 10 | 24 / 8 | 214 |
| 100 | d06-e08 | 33 | 37 | +4 | 26 / 6 | 27 / 4 | 166 |
| 250 | d16-e08 | 525 | 528 | +3 | 32 / 9 | 33 / 6 | 224 |
| 250 | d12-e08 | 562 | 569 | +7 | 31 / 8 | 36 / 7 | 275 |
| 250 | d08-e08 | 487 | 490 | +3 | 27 / 6 | 34 / 10 | 203 |
| 250 | d06-e08 | 442 | 451 | +9 | 25 / 9 | 24 / 8 | 184 |
| 500 | d16-e08 | 624 | 628 | +4 | 36 / 7 | 32 / 6 | 310 |
| 500 | d12-e08 | 634 | 650 | +16 | 34 / 8 | 37 / 7 | 263 |
| 500 | d08-e08 | 555 | 553 | -2 | 21 / 7 | 20 / 6 | 222 |
| 500 | d06-e08 | 531 | 531 | +0 | 22 / 9 | 19 / 7 | 180 |

### FP16 with its own calibration

Same development search and independent lock. A file larger than the original at that delay has no size advantage. The 24-layer reference uses different precision at the shorter and longer delays.

| ms | Layers × pass | MB | In time | Rate | Whole | Untouched | Alerts | Extra | Net | Limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | 823.2 | 93 | 9.9% | 0 | 389 | 27 / 4 | 17 | -63 | over |
| 100 | 12 × 12 | 621.7 | 104 | 11.1% | 1 | 385 | 30 / 7 | 16 | -52 | over |
| 100 | 8 × 12 | 420.2 | 84 | 9.0% | 1 | 444 | 25 / 9 | 20 | -72 | over |
| 100 | 6 × 8 | 319.4 | 33 | 3.5% | 1 | 447 | 25 / 6 | 13 | -123 | over |
| 250 | 16 × 8 | 823.2 | 532 | 56.7% | 278 | 316 | 37 / 7 | 21 | -70 | over |
| 250 | 12 × 8 | 621.7 | 586 | 62.5% | 317 | 300 | 47 / 15 | 19 | -16 | over |
| 250 | 8 × 8 | 420.2 | 515 | 54.9% | 208 | 373 | 21 / 7 | 16 | -87 | over |
| 250 | 6 × 8 | 319.4 | 469 | 50.0% | 207 | 394 | 29 / 8 | 13 | -133 | over |
| 500 | 16 × 8 | 823.2 | 639 | 68.1% | 615 | 282 | 36 / 7 | 23 | -102 | over |
| 500 | 12 × 8 | 621.7 | 647 | 69.0% | 613 | 271 | 28 / 6 | 15 | -94 | over |
| 500 | 8 × 8 | 420.2 | 562 | 59.9% | 561 | 369 | 22 / 6 | 15 | -179 | within |
| 500 | 6 × 8 | 319.4 | 549 | 58.5% | 545 | 382 | 24 / 8 | 12 | -192 | within |

### FP16 stricter

| ms | Layers × pass | MB | In time | Rate | Whole | Untouched | Alerts | Extra | Net | Limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | 823.2 | 88 | 9.4% | 1 | 507 | 21 / 3 | 12 | -68 | within |
| 100 | 12 × 12 | 621.7 | 101 | 10.8% | 1 | 490 | 26 / 4 | 10 | -55 | over |
| 100 | 8 × 12 | 420.2 | 60 | 6.4% | 0 | 495 | 14 / 6 | 13 | -96 | over |
| 100 | 6 × 12 | 319.4 | 54 | 5.8% | 1 | 588 | 23 / 4 | 13 | -102 | within |
| 250 | 16 × 8 | 823.2 | 485 | 51.7% | 258 | 404 | 22 / 5 | 20 | -117 | over |
| 250 | 12 × 8 | 621.7 | 531 | 56.6% | 200 | 349 | 23 / 4 | 14 | -71 | over |
| 250 | 8 × 8 | 420.2 | 466 | 49.7% | 161 | 412 | 16 / 3 | 15 | -136 | within |
| 250 | 6 × 8 | 319.4 | 418 | 44.6% | 111 | 453 | 15 / 6 | 9 | -184 | over |
| 500 | 16 × 8 | 823.2 | 559 | 59.6% | 522 | 359 | 22 / 3 | 14 | -182 | within |
| 500 | 12 × 8 | 621.7 | 598 | 63.8% | 558 | 312 | 20 / 4 | 14 | -143 | within |
| 500 | 8 × 8 | 420.2 | 521 | 55.5% | 519 | 410 | 16 / 3 | 15 | -220 | within |
| 500 | 6 × 8 | 319.4 | 480 | 51.2% | 478 | 452 | 15 / 6 | 9 | -261 | within |

### FP16 most restrictive

| ms | Layers × pass | MB | In time | Rate | Whole | Untouched | Alerts | Extra | Net | Limits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 16 × 8 | 823.2 | 18 | 1.9% | 0 | 523 | 10 / 2 | 8 | -138 | within |
| 100 | 12 × 8 | 621.7 | 10 | 1.1% | 1 | 509 | 15 / 2 | 8 | -146 | within |
| 100 | 8 × 12 | 420.2 | 33 | 3.5% | 1 | 573 | 8 / 3 | 9 | -123 | within |
| 100 | 6 × 12 | 319.4 | 27 | 2.9% | 0 | 822 | 8 / 1 | 5 | -129 | within |
| 250 | 16 × 8 | 823.2 | 402 | 42.9% | 168 | 433 | 14 / 3 | 13 | -200 | within |
| 250 | 12 × 8 | 621.7 | 463 | 49.4% | 182 | 415 | 16 / 3 | 11 | -139 | within |
| 250 | 8 × 8 | 420.2 | 410 | 43.7% | 145 | 473 | 11 / 3 | 12 | -192 | within |
| 250 | 6 × 8 | 319.4 | 372 | 39.7% | 96 | 512 | 10 / 4 | 9 | -230 | within |
| 500 | 16 × 8 | 823.2 | 507 | 54.1% | 502 | 424 | 16 / 4 | 13 | -234 | within |
| 500 | 12 × 8 | 621.7 | 574 | 61.2% | 511 | 337 | 18 / 2 | 13 | -167 | within |
| 500 | 8 × 8 | 420.2 | 475 | 50.6% | 474 | 457 | 15 / 3 | 14 | -266 | within |
| 500 | 6 × 8 | 319.4 | 436 | 46.5% | 432 | 497 | 11 / 3 | 9 | -305 | within |

### FP16 single-checkpoint diagnostic

| Checkpoint | MB | 100 ms | 250 ms | 500 ms | All limits | Smaller at all delays |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d06-e08 | 319.4 | 33 · 25 / 6 ↑ | 469 · 29 / 8 ↑ | 549 · 24 / 8 | over | yes |
| d06-e12 | 319.4 | 64 · 25 / 5 ↑ | 384 · 30 / 10 ↑ | 484 · 25 / 8 | over | yes |
| d08-e08 | 420.2 | 53 · 20 / 6 ↑ | 515 · 21 / 7 ↑ | 562 · 22 / 6 | over | no |
| d08-e12 | 420.2 | 84 · 25 / 9 ↑ | 451 · 26 / 9 ↑ | 527 · 22 / 7 | over | no |
| d12-e08 | 621.7 | 71 · 29 / 4 ↑ | 586 · 47 / 15 ↑ | 647 · 28 / 6 ↑ | over | no |
| d12-e12 | 621.7 | 104 · 30 / 7 ↑ | 490 · 35 / 8 ↑ | 575 · 35 / 8 ↑ | over | no |
| d16-e08 ★ | 823.2 | 93 · 27 / 4 ↑ | 532 · 37 / 7 ↑ | 639 · 36 / 7 ↑ | over | no |
| d16-e12 | 823.2 | 122 · 27 / 6 ↑ | 459 · 32 / 6 ↑ | 579 · 45 / 8 ↑ | over | no |

## Training and selection

Each retained speech layer has 25.19 million parameters. The counts include the 1.97 million parameter classifier. The total adds the frozen audio front end and omits 10,240 normalization constants, which are stored in both files. Size includes those constants and file headers. Training minutes sum all 12 epochs and exclude setup, feature caching, export and verification. FP16 refers to encoder precision. Both standard exports use FP32 for the classifier.

| Layers | Jointly trained, M | Total parameters, M | 4-bit MB | FP16 MB | Training min |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 | 405.0 | 409.6 | 244.4 | 823.2 | 14.8 |
| 12 | 304.2 | 308.8 | 187.6 | 621.7 | 10.8 |
| 8 | 203.5 | 208.1 | 130.8 | 420.2 | 7.8 |
| 6 | 153.1 | 157.7 | 102.4 | 319.4 | 5.9 |

### Estimated sizes for a narrower model

Planning estimates in decimal MB only. None of these widths was trained. For width d, one encoder block uses 24 × d² dense weights in groups of 64 (32 bytes of codes plus 4 bytes for scale and offset), plus 23 × d half-precision values. This formula matches the measured encoder bytes at width 1,024 for every depth. Keep the original 9.19 MB front end and add an FP16 projection from 1,024 to d with bias. Scale the five classifier inputs, each with 192 projection weights and two normalization values per channel. Use half precision for the classifier and approximate each header with the current file’s header size. Optimizer state, memory at runtime, and any projections used only during teaching are excluded.

| Layers | Width 320 | 384 | 448 | 512 |
| --- | ---: | ---: | ---: | ---: |
| 6 | 20.9 | 24.8 | 29.4 | 34.6 |
| 8 | 23.7 | 28.8 | 34.8 | 41.8 |
| 12 | 29.3 | 36.9 | 45.8 | 56.0 |
| 16 | 34.9 | 44.9 | 56.7 | 70.3 |

### Checkpoint choices

Rows show the mean training loss and time for that epoch on one GPU. The last four columns use 764 development targets in 9,196 clips. ★ marks a depth’s primary choice at that delay. Ranking considers coverage, whole mutes, exposure and interruptions. The highest timely count alone does not choose the pass.

### 4-bit deployment

| Model | Training loss | Epoch, s | 100 ms | 250 ms | 500 ms | Untouched by delay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d16-e08 | 0.0305 | 123.4 | 118 ★ | 488 ★ | 559 ★ | 309 / 238 / 190 |
| d16-e12 | 0.0183 | 123.9 | 58 | 467 | 505 | 318 / 258 / 250 |
| d12-e08 | 0.0326 | 89.6 | 69 ★ | 490 ★ | 547 ★ | 274 / 229 / 212 |
| d12-e12 | 0.0200 | 89.6 | 79 | 442 | 498 | 323 / 277 / 261 |
| d08-e08 | 0.0350 | 64.2 | 45 | 434 ★ | 506 ★ | 346 / 289 / 252 |
| d08-e12 | 0.0214 | 64.2 | 62 ★ | 410 | 491 | 326 / 303 / 244 |
| d06-e08 | 0.0392 | 47.3 | 41 ★ | 421 ★ | 483 ★ | 373 / 262 / 274 |
| d06-e12 | 0.0248 | 47.3 | 45 | 366 | 425 | 391 / 326 / 330 |

### FP16 control

| Model | Training loss | Epoch, s | 100 ms | 250 ms | 500 ms | Untouched by delay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| d16-e08 | 0.0305 | 123.4 | 105 ★ | 503 ★ | 576 ★ | 277 / 201 / 174 |
| d16-e12 | 0.0183 | 123.9 | 116 | 432 | 524 | 366 / 265 / 228 |
| d12-e08 | 0.0326 | 89.6 | 79 | 513 ★ | 562 ★ | 248 / 217 / 189 |
| d12-e12 | 0.0200 | 89.6 | 101 ★ | 449 | 508 | 290 / 254 / 252 |
| d08-e08 | 0.0350 | 64.2 | 58 | 494 ★ | 524 ★ | 274 / 240 / 234 |
| d08-e12 | 0.0214 | 64.2 | 77 ★ | 428 | 488 | 308 / 282 / 247 |
| d06-e08 | 0.0392 | 47.3 | 40 ★ | 436 ★ | 499 ★ | 320 / 267 / 257 |
| d06-e12 | 0.0248 | 47.3 | 64 | 356 | 445 | 436 / 336 / 296 |

## Records

The two selection files contain all 72 setting choices for each precision, including alternate alert budgets. The primary study scores two extra half-classifier exports for 90 comparison rows in total. The separate FP16 study scores 72 rows.

- 4-bit selection SHA-256 `08d26a37a4b967a9af317c85b5a2b75fd5b37877367186db24cda0e3d7d36128`

- FP16 selection SHA-256 `555ff81368a2bff8ef1729badccaa4fb9c5be39debc307b0a8953ac10fee66c4`

- Secondary replay SHA-256 `da05554251e8f655dda0c07de58d77e5c2bc87a9d0ae9c9de6b859897d8a67a5`
