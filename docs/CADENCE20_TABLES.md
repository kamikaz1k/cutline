# Twenty millisecond decisions · measurement appendix

[Findings](CADENCE20.md) · [Plan](CADENCE20_PROTOCOL.md) · [Timing supplement](CADENCE20_SHIFT_CHECK.md) · [Aggregate CSV](../artifacts/detection/cadence20/results/aggregate.csv)

All delays and grids are milliseconds. The test has 10,610 clips, 938 timed targets, 10.357 hours of ordinary speech and 1.875 hours of clean soundalikes. Exclude 13 untimed target clips from the two negative sets. We used paired 95% intervals from 5,000 resamples of linked groups. These are descriptive intervals on a repeatedly used benchmark. The words, settings and offsets are not independent trials.

The previous best at 100 ms is adaptive Earlybird. At 250 ms it is the matched tuned Nemotron on the 10 ms grid and the direct second classifier on the 20 ms grid. At 500 ms it is staged Nemotron with text assistance. The grid determines how finely the player can place a cut. The new detector always sees 20 ms of new audio per update.

## 10 ms edit grid

Previous best → primary. A single correct-class alert has to cover the word from the first phoneme boundary through the end. Pass includes full mutes. The last column removes each of the 34 target-bearing groups in turn and shows the range of net counts.

| Delay | On time | Now | Net | Gained / lost | 95% change, pp | Leave one out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 102 → 156 | 16.6% | +54 | +108 / −54 | +2.44 to +9.08 | +35 to +56 |
| 250 | 597 → 602 | 64.2% | +5 | +84 / −79 | -1.69 to +3.99 | -2 to +9 |
| 500 | 741 → 700 | 74.6% | -41 | +62 / −103 | -8.49 to +0.51 | -44 to -20 |

Matched counts correct alerts even if late. Full requires the paired alert to cover the entire word. Union allows any combination of cuts, including accidental overlap, to cover the required part. Open counts completely untouched targets. Residual seconds measure exposed sound beyond the allowance. Outside seconds count all cuts outside marked spans on the timed positive clips.

| Delay | Matched | Full | Union | Open | Residual s | Outside s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 563 → 584 | 1 → 3 | 103 → 161 | 499 → 389 | 149.38 → 119.35 | 112.97 → 116.42 |
| 250 | 691 → 703 | 230 → 312 | 599 → 606 | 245 → 238 | 59.62 → 60.88 | 118.36 → 147.36 |
| 500 | 877 → 710 | 721 → 681 | 743 → 706 | 101 → 222 | 33.95 → 50.63 | 330.08 → 288.48 |

False alerts before merging. Rate intervals are paired differences in alerts per hour. The extra column counts unmatched alerts on timed positives. The last column adds that third check to the two primary limits.

| Delay | Ordinary | 95% change/h | Soundalikes | 95% change/h | Extra | All three pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 26 → 24 | -1.79 to +1.79 | 9 → 4 | -4.90 to -0.69 | 11 → 11 | yes |
| 250 | 22 → 21 | -1.02 to +0.92 | 8 → 5 | -3.52 to +0.00 | 16 → 13 | yes |
| 500 | 26 → 20 | -2.28 to +1.03 | 13 → 5 | -8.07 to -1.10 | 20 → 17 | yes |

The same count can hide different mistakes. For each control group the last two columns give the number of clips affected by both systems, the new system only and the previous system only.

| Delay | Ordinary muted s | Similar muted s | Ordinary, both / new / old | Similar, both / new / old |
| --- | ---: | ---: | ---: | ---: |
| 100 | 8.02 → 7.21 | 2.83 → 1.23 | 1 / 23 / 25 | 3 / 1 / 6 |
| 250 | 9.52 → 9.22 | 3.54 → 2.02 | 9 / 12 / 13 | 3 / 2 / 5 |
| 500 | 16.68 → 13.61 | 7.67 → 3.23 | 8 / 12 / 18 | 1 / 4 / 12 |

Each cell gives timely mutes · ordinary / similar false alerts. Old tuned is the previous 80 ms Nemotron at matched sensitivity. Recalibrated and every fourth both use the new representation. The first recalibrates an 80 ms decision rule. The second preserves the rapid detector’s scores, smoothing and threshold.

| Delay | Previous best | Old tuned | 80 ms recalibrated | Every fourth | 20 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 102 · 26 / 9 | 119 · 34 / 13 | 105 · 21 / 5 | 106 · 15 / 2 | 156 · 24 / 4 |
| 250 | 597 · 22 / 8 | 597 · 22 / 8 | 601 · 24 / 5 | 540 · 15 / 4 | 602 · 21 / 5 |
| 500 | 741 · 26 / 13 | 718 · 27 / 11 | 707 · 19 / 3 | 646 · 16 / 4 | 700 · 20 / 5 |

Sensitivity checks were selected independently on development speech. A check mark means both historical control limits held on this replay. The primary result stays fixed.

| Delay | Strict | Primary | Less restrictive |
| --- | ---: | ---: | ---: |
| 100 | 114 · 18 / 4 ✓ | 156 · 24 / 4 ✓ | 187 · 33 / 6 × |
| 250 | 573 · 19 / 4 ✓ | 602 · 21 / 5 ✓ | 642 · 32 / 8 × |
| 500 | 673 · 18 / 4 ✓ | 700 · 20 / 5 ✓ | 731 · 32 / 9 × |

The first five counts partition 938 targets. Late at zero assumes free computation at the recorded decision time. Service late crosses the deadline due to service and queueing. Short means the paired mute ended too soon. Critical is a subset of passes for which waiting until the next standard 80 ms decision would be late even with free computation. New critical restricts those passes to gains over the historical reference.

| Delay | Pass | No match | Late at zero | Service late | Short | Critical | New critical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 156 | 354 | 408 | 17 | 3 | 33 | 29 |
| 250 | 602 | 235 | 91 | 8 | 2 | 18 | 9 |
| 500 | 700 | 228 | 6 | 2 | 2 | 3 | 0 |

## 20 ms edit grid

Previous best → primary. A single correct-class alert has to cover the word from the first phoneme boundary through the end. Pass includes full mutes. The last column removes each of the 34 target-bearing groups in turn and shows the range of net counts.

| Delay | On time | Now | Net | Gained / lost | 95% change, pp | Leave one out |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 94 → 142 | 15.1% | +48 | +98 / −50 | +2.19 to +8.00 | +32 to +50 |
| 250 | 589 → 599 | 63.9% | +10 | +122 / −112 | -4.90 to +6.31 | -14 to +21 |
| 500 | 739 → 698 | 74.4% | -41 | +64 / −105 | -8.81 to +0.76 | -44 to -18 |

Matched counts correct alerts even if late. Full requires the paired alert to cover the entire word. Union allows any combination of cuts, including accidental overlap, to cover the required part. Open counts completely untouched targets. Residual seconds measure exposed sound beyond the allowance. Outside seconds count all cuts outside marked spans on the timed positive clips.

| Delay | Matched | Full | Union | Open | Residual s | Outside s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 563 → 584 | 1 → 3 | 95 → 147 | 500 → 403 | 152.80 → 122.14 | 111.70 → 116.02 |
| 250 | 646 → 703 | 122 → 312 | 591 → 603 | 293 → 238 | 69.98 → 61.09 | 123.10 → 146.20 |
| 500 | 877 → 710 | 721 → 681 | 741 → 704 | 101 → 223 | 34.32 → 50.70 | 325.24 → 284.18 |

False alerts before merging. Rate intervals are paired differences in alerts per hour. The extra column counts unmatched alerts on timed positives. The last column adds that third check to the two primary limits.

| Delay | Ordinary | 95% change/h | Soundalikes | 95% change/h | Extra | All three pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 26 → 24 | -1.79 to +1.79 | 9 → 4 | -4.90 to -0.69 | 11 → 11 | yes |
| 250 | 31 → 21 | -2.30 to +0.65 | 15 → 5 | -9.10 to -1.26 | 18 → 13 | yes |
| 500 | 26 → 20 | -2.28 to +1.03 | 13 → 5 | -8.07 to -1.10 | 20 → 17 | yes |

The same count can hide different mistakes. For each control group the last two columns give the number of clips affected by both systems, the new system only and the previous system only.

| Delay | Ordinary muted s | Similar muted s | Ordinary, both / new / old | Similar, both / new / old |
| --- | ---: | ---: | ---: | ---: |
| 100 | 7.76 → 7.06 | 2.74 → 1.20 | 1 / 23 / 25 | 3 / 1 / 6 |
| 250 | 13.86 → 9.12 | 6.66 → 1.98 | 2 / 19 / 29 | 3 / 2 / 11 |
| 500 | 16.50 → 13.52 | 7.60 → 3.22 | 8 / 12 / 18 | 1 / 4 / 12 |

Each cell gives timely mutes · ordinary / similar false alerts. Old tuned is the previous 80 ms Nemotron at matched sensitivity. Recalibrated and every fourth both use the new representation. The first recalibrates an 80 ms decision rule. The second preserves the rapid detector’s scores, smoothing and threshold.

| Delay | Previous best | Old tuned | 80 ms recalibrated | Every fourth | 20 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 94 · 26 / 9 | 119 · 34 / 13 | 105 · 21 / 5 | 106 · 15 / 2 | 142 · 24 / 4 |
| 250 | 589 · 31 / 15 | 582 · 22 / 8 | 593 · 24 / 5 | 529 · 15 / 4 | 599 · 21 / 5 |
| 500 | 739 · 26 / 13 | 718 · 27 / 11 | 707 · 19 / 3 | 646 · 16 / 4 | 698 · 20 / 5 |

Sensitivity checks were selected independently on development speech. A check mark means both historical control limits held on this replay. The primary result stays fixed.

| Delay | Strict | Primary | Less restrictive |
| --- | ---: | ---: | ---: |
| 100 | 96 · 18 / 4 ✓ | 142 · 24 / 4 ✓ | 171 · 33 / 6 × |
| 250 | 572 · 19 / 4 ✓ | 599 · 21 / 5 ✓ | 638 · 32 / 8 × |
| 500 | 672 · 18 / 4 ✓ | 698 · 20 / 5 ✓ | 730 · 32 / 9 × |

The first five counts partition 938 targets. Late at zero assumes free computation at the recorded decision time. Service late crosses the deadline due to service and queueing. Short means the paired mute ended too soon. Critical is a subset of passes for which waiting until the next standard 80 ms decision would be late even with free computation. New critical restricts those passes to gains over the historical reference.

| Delay | Pass | No match | Late at zero | Service late | Short | Critical | New critical |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 142 | 354 | 408 | 31 | 3 | 19 | 16 |
| 250 | 599 | 235 | 94 | 8 | 2 | 29 | 15 |
| 500 | 698 | 228 | 6 | 4 | 2 | 1 | 0 |

## Where the gains came from

Primary, 10 ms cuts. Parentheses show gained and lost individual words. Several groups are too small to support class-level conclusions.

| Word | Targets | 100 ms | 250 ms | 500 ms |
| --- | ---: | ---: | ---: | ---: |
| asshole | 11 | 0 → 1 (+1/−0) | 3 → 4 (+2/−1) | 6 → 4 (+0/−2) |
| bitch | 45 | 1 → 0 (+0/−1) | 5 → 8 (+4/−1) | 16 → 18 (+8/−6) |
| damn | 78 | 9 → 2 (+1/−8) | 30 → 12 (+0/−18) | 43 → 28 (+3/−18) |
| fuck | 192 | 20 → 41 (+30/−9) | 119 → 142 (+31/−8) | 152 → 156 (+17/−13) |
| fucking | 317 | 15 → 29 (+25/−11) | 235 → 240 (+29/−24) | 278 → 281 (+20/−17) |
| shit | 295 | 57 → 83 (+51/−25) | 205 → 196 (+18/−27) | 246 → 213 (+14/−47) |

Paired 95% intervals for secondary outcomes. Positive saved milliseconds mean less speech leaked after the opening sound. Positive outside milliseconds mean more audio was removed outside marked words. Both durations use all targets as the denominator.

| Delay | Full | Change, pp | Saved ms / word | Outside ms / word |
| --- | ---: | ---: | ---: | ---: |
| 100 | 1 → 3 | -0.22 to +0.62 | +13.85 to +46.37 | -12.38 to +17.77 |
| 250 | 230 → 312 | +6.00 to +12.77 | -5.64 to +3.64 | +16.59 to +42.79 |
| 500 | 721 → 681 | -8.30 to +0.26 | -25.89 to -7.96 | -80.22 to -7.15 |

The first three columns move the 930 estimated first-phone boundaries within each word, leaving all decisions unchanged. The last two rescore only the 263 cases where two PocketSphinx alignments agree within 40 ms at the transition and 80 ms at the endpoints. These are correlated automatic alignments. The 263 are a selected subset.

| Delay | 40 ms earlier | As marked | 40 ms later | 263 original | 263 alternate |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 43 → 101 | 102 → 156 | 125 → 238 | 38 → 46 | 37 → 44 |
| 250 | 505 → 560 | 597 → 602 | 639 → 635 | 192 → 185 | 189 → 183 |
| 500 | 737 → 697 | 741 → 700 | 757 → 703 | 223 → 215 | 223 → 215 |

## Computation and continuous playback

A separate stream of 236 joined excerpts from these same test clips contains 116 targets. The first two comparisons distinguish replaying those excerpts in isolation from feeding them through without resets. Each row uses the previous best for that delay and grid, then the primary model. Clean alerts are unmatched alerts by input tick. Control seconds count all overlap with clean speech, including spillover. A gap or adjacent clip can receive a late alert. The smaller stream is a stress check on the same material.

| Grid / delay | Isolated | Joined | Full | Open | Ordinary / similar | Control s | Residual s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 / 100 | 7 → 13 | 4 → 14 | 0 → 1 | 74 → 63 | 1 / 1 → 0 / 1 | 0.94 → 0.53 | 21.29 → 17.75 |
| 10 / 250 | 63 → 60 | 54 → 57 | 19 → 30 | 45 → 44 | 2 / 1 → 3 / 1 | 1.57 → 2.52 | 11.88 → 11.36 |
| 10 / 500 | 80 → 74 | 83 → 73 | 79 → 72 | 12 → 42 | 3 / 0 → 3 / 1 | 3.29 → 3.57 | 4.06 → 10.21 |
| 20 / 100 | 4 → 12 | 4 → 13 | 0 → 1 | 76 → 65 | 1 / 1 → 0 / 1 | 0.94 → 0.52 | 21.52 → 18.06 |
| 20 / 250 | 65 → 59 | 59 → 56 | 13 → 30 | 42 → 44 | 1 / 1 → 3 / 1 | 1.20 → 2.52 | 11.47 → 11.42 |
| 20 / 500 | 80 → 74 | 83 → 73 | 79 → 72 | 12 → 43 | 3 / 0 → 3 / 1 | 3.28 → 3.54 | 4.14 → 10.22 |

Sequential Mac inference took 51.6% of the audio duration in active compute. Timing covers a 320-sample input, cached speech features and the three primary gates, one per delay. The sensitivity checks reuse those same timings. Light ticks refresh the first eight blocks. Full ticks update all 24. Service combines both kinds. Wait includes queued work. Times are milliseconds. The queue exceeded 20 ms on 6,617 ticks and reached 820.1 ms at its worst. A late update can catch up before playback. Scheduling, rendering and output hardware are separate.

| Update | Count | Mean | Median | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| light | 43,512 | 7.36 | 6.98 | 9.92 | 13.48 |
| full | 14,504 | 19.18 | 19.22 | 23.77 | 29.03 |
| service | 58,016 | 10.31 | 7.53 | 21.72 | 24.39 |
| wait | 58,016 | 11.47 | 7.80 | 22.08 | 32.19 |

At 250 ms on the joined stream, the direct second classifier passed 59 with the original editor. With 10 ms edit precision its documented range is 59–62. The upper bound gives those same alerts the earliest possible processing time. Its two false-alert counts are 1 / 1. The 54-pass comparison above follows the earlier *clip* leader as planned.

Additional continuous checks use the same sequential score trace and recorded queue. Each cell gives on-time edits · ordinary / similar alerts. The final three columns reprice the 20 ms rule with a constant mean full cost and 8 ms light cost, 8 ms throughout and zero cost.

| Grid / delay | 80 ms recalibrated | Every fourth | 20 ms | Mean schedule | Common 8 ms | Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 / 100 | 9 · 2 / 1 | 7 · 0 / 0 | 14 · 0 / 1 | 16 | 16 | 18 |
| 10 / 250 | 54 · 2 / 0 | 49 · 2 / 0 | 57 · 3 / 1 | 58 | 58 | 60 |
| 10 / 500 | 73 · 3 / 1 | 67 · 2 / 1 | 73 · 3 / 1 | 73 | 73 | 73 |
| 20 / 100 | 9 · 2 / 1 | 6 · 0 / 0 | 13 · 0 / 1 | 16 | 16 | 18 |
| 20 / 250 | 53 · 2 / 0 | 48 · 2 / 0 | 56 · 3 / 1 | 58 | 58 | 58 |
| 20 / 500 | 73 · 3 / 1 | 67 · 2 / 1 | 73 · 3 / 1 | 73 | 73 | 73 |

A scalar queue reproduced the full trace. Runs count contiguous periods above the stated processing delay. Cost is the number of single updates taking that long. Wait includes work left over from earlier updates.

| Above ms | Cost | Wait | Runs | Longest run in ticks |
| --- | ---: | ---: | ---: | ---: |
| 20 | 6079 | 6617 | 5893 | 92 |
| 40 | 86 | 447 | 84 | 88 |
| 80 | 18 | 179 | 24 | 84 |
| 100 | 10 | 134 | 15 | 83 |
| 230 | 1 | 68 | 1 | 68 |
| 250 | 1 | 65 | 1 | 65 |
| 480 | 0 | 34 | 1 | 34 |
| 500 | 0 | 32 | 1 | 32 |

Replay of the isolated clip decisions using the continuous service trace rotated through 12 phase-aligned positions. This keeps consecutive stalls together. The free column sets service to zero and retains the playback guard. These are timing sensitivity ranges, not confidence intervals.

| Grid / delay | Primary | Measured min | Median | Max | Free |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 / 100 | 156 | 148 | 151.5 | 154 | 173 |
| 10 / 250 | 602 | 596 | 599.0 | 601 | 610 |
| 10 / 500 | 700 | 697 | 699.5 | 700 | 702 |
| 20 / 100 | 142 | 136 | 137.0 | 141 | 173 |
| 20 / 250 | 599 | 595 | 596.5 | 599 | 607 |
| 20 / 500 | 698 | 696 | 697.5 | 698 | 702 |

Original 20 ms editor. The first five columns give all methods an identical 8 ms service time. The last uses the rapid model with 1.5× the full-update cost and 14 ms per intermediate tick. The old tuned control uses its matched rule, which exceeded the historical limits at some delays.

| Delay | Previous best | Old tuned | 80 ms recalibrated | Every fourth | Rapid | Rapid, slow hardware |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 94 | 119 | 105 | 106 | 142 | 137 |
| 250 | 589 | 612 | 612 | 560 | 607 | 589 |
| 500 | 739 | 718 | 707 | 646 | 698 | 698 |

## Shift the waveform

Add real silence to the front, shift every label equally and shorten trailing padding. Every pass recomputes speech features and hidden states. The four columns use identical settings and the original service clock. These are four views of the same targets. Each cell gives timely mutes · ordinary / similar false alerts. All, some and none partition the 938 words according to which offsets worked. Historical references are available on the unshifted recordings only.

| Grid / delay | Decisions | 0 ms | +20 ms | +40 ms | +60 ms | All | Some | None |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 / 100 | 20 ms | 156 · 24 / 4 | 155 · 19 / 6 | 141 · 25 / 5 | 150 · 27 / 4 | 106 | 98 | 734 |
| 10 / 100 | Every fourth | 106 · 15 / 2 | 107 · 13 / 4 | 104 · 14 / 4 | 106 · 17 / 3 | 60 | 97 | 781 |
| 10 / 100 | Recalibrated | 105 · 21 / 5 | 111 · 21 / 4 | 111 · 20 / 4 | 109 · 21 / 3 | 44 | 137 | 757 |
| 10 / 250 | 20 ms | 602 · 21 / 5 | 601 · 24 / 3 | 614 · 27 / 4 | 596 · 26 / 5 | 548 | 105 | 285 |
| 10 / 250 | Every fourth | 540 · 15 / 4 | 543 · 15 / 1 | 533 · 16 / 4 | 530 · 20 / 3 | 443 | 180 | 315 |
| 10 / 250 | Recalibrated | 601 · 24 / 5 | 605 · 23 / 4 | 592 · 23 / 4 | 583 · 28 / 4 | 509 | 162 | 267 |
| 10 / 500 | 20 ms | 700 · 20 / 5 | 692 · 22 / 3 | 698 · 23 / 4 | 689 · 25 / 5 | 651 | 87 | 200 |
| 10 / 500 | Every fourth | 646 · 16 / 4 | 651 · 12 / 1 | 641 · 14 / 4 | 648 · 19 / 3 | 580 | 119 | 239 |
| 10 / 500 | Recalibrated | 707 · 19 / 3 | 696 · 29 / 2 | 678 · 27 / 5 | 697 · 27 / 3 | 640 | 101 | 197 |
| 20 / 100 | 20 ms | 142 · 24 / 4 | 144 · 19 / 6 | 127 · 25 / 5 | 138 · 27 / 4 | 100 | 83 | 755 |
| 20 / 100 | Every fourth | 106 · 15 / 2 | 107 · 13 / 4 | 104 · 14 / 4 | 106 · 17 / 3 | 60 | 97 | 781 |
| 20 / 100 | Recalibrated | 105 · 21 / 5 | 111 · 21 / 4 | 111 · 20 / 4 | 109 · 21 / 3 | 44 | 137 | 757 |
| 20 / 250 | 20 ms | 599 · 21 / 5 | 598 · 24 / 3 | 612 · 27 / 4 | 594 · 26 / 5 | 544 | 106 | 288 |
| 20 / 250 | Every fourth | 529 · 15 / 4 | 528 · 15 / 1 | 519 · 16 / 4 | 522 · 20 / 3 | 426 | 190 | 322 |
| 20 / 250 | Recalibrated | 593 · 24 / 5 | 594 · 23 / 4 | 587 · 23 / 4 | 576 · 28 / 4 | 495 | 170 | 273 |
| 20 / 500 | 20 ms | 698 · 20 / 5 | 691 · 22 / 3 | 698 · 23 / 4 | 688 · 25 / 5 | 649 | 89 | 200 |
| 20 / 500 | Every fourth | 646 · 16 / 4 | 651 · 12 / 1 | 641 · 14 / 4 | 648 · 19 / 3 | 580 | 119 | 239 |
| 20 / 500 | Recalibrated | 707 · 19 / 3 | 696 · 29 / 2 | 678 · 27 / 5 | 697 · 27 / 3 | 640 | 101 | 197 |

Paired change for the 20 ms system minus each slower control, on the same shifted waveform. Each cell gives change in timely mutes · change in ordinary / similar false alerts. A positive second or third number costs more false alerts than that control.

| Grid / delay | Control | 0 ms | +20 ms | +40 ms | +60 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 / 100 | Every fourth | +50 · +9 / +2 | +48 · +6 / +2 | +37 · +11 / +1 | +44 · +10 / +1 |
| 10 / 100 | Recalibrated | +51 · +3 / -1 | +44 · -2 / +2 | +30 · +5 / +1 | +41 · +6 / +1 |
| 10 / 250 | Every fourth | +62 · +6 / +1 | +58 · +9 / +2 | +81 · +11 / +0 | +66 · +6 / +2 |
| 10 / 250 | Recalibrated | +1 · -3 / +0 | -4 · +1 / -1 | +22 · +4 / +0 | +13 · -2 / +1 |
| 10 / 500 | Every fourth | +54 · +4 / +1 | +41 · +10 / +2 | +57 · +9 / +0 | +41 · +6 / +2 |
| 10 / 500 | Recalibrated | -7 · +1 / +2 | -4 · -7 / +1 | +20 · -4 / -1 | -8 · -2 / +2 |
| 20 / 100 | Every fourth | +36 · +9 / +2 | +37 · +6 / +2 | +23 · +11 / +1 | +32 · +10 / +1 |
| 20 / 100 | Recalibrated | +37 · +3 / -1 | +33 · -2 / +2 | +16 · +5 / +1 | +29 · +6 / +1 |
| 20 / 250 | Every fourth | +70 · +6 / +1 | +70 · +9 / +2 | +93 · +11 / +0 | +72 · +6 / +2 |
| 20 / 250 | Recalibrated | +6 · -3 / +0 | +4 · +1 / -1 | +25 · +4 / +0 | +18 · -2 / +1 |
| 20 / 500 | Every fourth | +52 · +4 / +1 | +40 · +10 / +2 | +57 · +9 / +0 | +40 · +6 / +2 |
| 20 / 500 | Recalibrated | -9 · +1 / +2 | -5 · -7 / +1 | +20 · -4 / -1 | -9 · -2 / +2 |

## Shift the opportunity to act

This cheaper diagnostic leaves the waveform and every score fixed. Act only once per 80 ms, first at 20, 40, 60 or 80 ms. The last three columns count words that pass with any schedule, with all four, or exclusively with rapid decisions. Picking the best schedule for each word would require hindsight.

| Grid / delay | 20 ms | 40 ms | 60 ms | 80 ms | Any | All | Rapid only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 / 100 | 106 · 15 / 2 | 108 · 14 / 3 | 68 · 12 / 2 | 104 · 11 / 3 | 158 | 48 | 0 |
| 10 / 250 | 540 · 15 / 4 | 549 · 18 / 4 | 547 · 16 / 3 | 551 · 14 / 3 | 602 | 478 | 0 |
| 10 / 500 | 646 · 16 / 4 | 656 · 18 / 4 | 674 · 14 / 3 | 671 · 12 / 3 | 700 | 628 | 0 |
| 20 / 100 | 106 · 15 / 2 | 97 · 14 / 3 | 60 · 12 / 2 | 90 · 11 / 3 | 143 | 36 | 0 |
| 20 / 250 | 529 · 15 / 4 | 549 · 18 / 4 | 547 · 16 / 3 | 551 · 14 / 3 | 599 | 475 | 0 |
| 20 / 500 | 646 · 16 / 4 | 655 · 18 / 4 | 672 · 14 / 3 | 669 · 12 / 3 | 698 | 627 | 0 |

## Sensitivity to the original alert ceilings

Exploratory check after seeing the primary offset study. We replayed all 18 rules already sealed on development, with the same thresholds and stored model scores. Each cell gives on-time targets · ordinary / soundalike alerts, using 10 ms edit precision. Matched was the less restrictive setting. The 80 ms rows recalibrate decisions on the same rapid features.

All counts words passing at all four offsets. Caps gives the number of alignments meeting the two fixed original alert ceilings. Three adds the ceiling for extra alerts on target clips. These ceilings are practical stress tests. Only the first column of results has historical scores on the same recordings at the same alignment. Joined uses a 116-word subset and gives measured results for the 20 ms model. The recalibrated primary joined control appears in the earlier table.

| Delay | Preset | Step | Original | +20 ms | +40 ms | +60 ms | All | Caps / 4 | Three / 4 | Joined / 116 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | strict | 20 | 114 · 18 / 4 | 126 · 15 / 2 | 121 · 18 / 3 | 119 · 23 / 4 | 77 | 4 | 2 | 11 · 3 / 1 |
| 100 | strict | 80 | 78 · 15 / 3 | 84 · 11 / 3 | 91 · 17 / 3 | 85 · 17 / 3 | 31 | 4 | 4 | — |
| 100 | primary | 20 | 156 · 24 / 4 | 155 · 19 / 6 | 141 · 25 / 5 | 150 · 27 / 4 | 106 | 3 | 3 | 14 · 0 / 1 |
| 100 | primary | 80 | 105 · 21 / 5 | 111 · 21 / 4 | 111 · 20 / 4 | 109 · 21 / 3 | 44 | 4 | 1 | — |
| 100 | matched | 20 | 187 · 33 / 6 | 188 · 29 / 8 | 182 · 35 / 8 | 185 · 37 / 5 | 126 | 0 | 0 | 15 · 1 / 1 |
| 100 | matched | 80 | 143 · 24 / 7 | 146 · 33 / 5 | 141 · 25 / 7 | 146 · 32 / 5 | 79 | 2 | 1 | — |
| 250 | strict | 20 | 573 · 19 / 4 | 572 · 17 / 3 | 578 · 20 / 4 | 569 · 23 / 4 | 512 | 3 | 3 | 52 · 3 / 1 |
| 250 | strict | 80 | 530 · 17 / 3 | 541 · 13 / 1 | 526 · 13 / 4 | 514 · 18 / 3 | 424 | 4 | 4 | — |
| 250 | primary | 20 | 602 · 21 / 5 | 601 · 24 / 3 | 614 · 27 / 4 | 596 · 26 / 5 | 548 | 1 | 1 | 57 · 3 / 1 |
| 250 | primary | 80 | 601 · 24 / 5 | 605 · 23 / 4 | 592 · 23 / 4 | 583 · 28 / 4 | 509 | 0 | 0 | — |
| 250 | matched | 20 | 642 · 32 / 8 | 637 · 36 / 7 | 643 · 35 / 9 | 630 · 35 / 7 | 584 | 0 | 0 | 58 · 3 / 1 |
| 250 | matched | 80 | 632 · 29 / 10 | 633 · 37 / 7 | 631 · 39 / 8 | 622 · 35 / 8 | 539 | 0 | 0 | — |
| 500 | strict | 20 | 673 · 18 / 4 | 673 · 16 / 2 | 671 · 19 / 3 | 674 · 23 / 4 | 631 | 4 | 4 | 71 · 3 / 1 |
| 500 | strict | 80 | 661 · 16 / 3 | 666 · 12 / 1 | 653 · 12 / 4 | 662 · 18 / 3 | 600 | 4 | 4 | — |
| 500 | primary | 20 | 700 · 20 / 5 | 692 · 22 / 3 | 698 · 23 / 4 | 689 · 25 / 5 | 651 | 4 | 4 | 73 · 3 / 1 |
| 500 | primary | 80 | 707 · 19 / 3 | 696 · 29 / 2 | 678 · 27 / 5 | 697 · 27 / 3 | 640 | 1 | 0 | — |
| 500 | matched | 20 | 731 · 32 / 9 | 723 · 36 / 7 | 720 · 34 / 7 | 720 · 31 / 7 | 677 | 0 | 0 | 78 · 3 / 1 |
| 500 | matched | 80 | 726 · 26 / 4 | 715 · 32 / 4 | 699 · 31 / 5 | 713 · 29 / 3 | 663 | 1 | 0 | — |

## Earlybird on the same shifted clips

[Additional 100 ms check](CADENCE20_EARLYBIRD_CHECK.md). This comparison was proposed after the primary offset study. The original primary results and choices remain fixed. Service traces remain tied to each detector’s clock. Each cell gives timely mutes · ordinary / soundalike alerts. The first two rows per grid distinguish the reference using serial checks from a batch-only estimate.

| Edit ms | System | Original | +20 ms | +40 ms | +60 ms | All | Some | None |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | Earlybird | 94 · 26 / 9 | 94 · 24 / 9 | 84 · 30 / 10 | 99 · 22 / 11 | 17 | 185 | 736 |
| 20 | Earlybird batch only | 94 · 26 / 9 | 94 · 24 / 9 | 83 · 30 / 10 | 98 · 22 / 11 | 17 | 184 | 737 |
| 20 | 20 ms primary | 142 · 24 / 4 | 144 · 19 / 6 | 127 · 25 / 5 | 138 · 27 / 4 | 100 | 83 | 755 |
| 20 | 20 ms strict | 96 · 18 / 4 | 103 · 15 / 2 | 107 · 18 / 3 | 98 · 23 / 4 | 71 | 59 | 808 |
| 20 | 20 ms less restrictive | 171 · 33 / 6 | 170 · 29 / 8 | 162 · 35 / 8 | 169 · 37 / 5 | 121 | 98 | 719 |
| 10 | Earlybird | 102 · 26 / 9 | 108 · 24 / 9 | 86 · 30 / 10 | 109 · 22 / 11 | 21 | 192 | 725 |
| 10 | Earlybird batch only | 102 · 26 / 9 | 108 · 24 / 9 | 85 · 30 / 10 | 108 · 22 / 11 | 21 | 191 | 726 |
| 10 | 20 ms primary | 156 · 24 / 4 | 155 · 19 / 6 | 141 · 25 / 5 | 150 · 27 / 4 | 106 | 98 | 734 |
| 10 | 20 ms strict | 114 · 18 / 4 | 126 · 15 / 2 | 121 · 18 / 3 | 119 · 23 / 4 | 77 | 86 | 775 |
| 10 | 20 ms less restrictive | 187 · 33 / 6 | 188 · 29 / 8 | 182 · 35 / 8 | 185 · 37 / 5 | 126 | 123 | 689 |

Primary 20 ms detector versus adaptive Earlybird at the same offset and edit precision. The paired interval is for change in coverage in percentage points, resampling linked groups. Alerts gives the changes on ordinary speech and soundalikes. Extra counts unmatched alerts on target clips. Both compares the two control counts on the corresponding shifted recordings.

| Grid | Offset | Gains / losses | Net | 95% change, pp | Alerts | Extra | Both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 0 | +98 / −50 | +48 | +2.19 to +8.00 | -2 / -5 | +0 | yes |
| 20 | 20 | +97 / −47 | +50 | +2.00 to +8.62 | -5 / -3 | -3 | yes |
| 20 | 40 | +81 / −38 | +43 | +1.60 to +7.34 | -5 / -5 | -3 | yes |
| 20 | 60 | +81 / −42 | +39 | +0.20 to +7.63 | +5 / -7 | +1 | no |
| 10 | 0 | +108 / −54 | +54 | +2.44 to +9.08 | -2 / -5 | +0 | yes |
| 10 | 20 | +103 / −56 | +47 | +1.15 to +9.15 | -5 / -3 | -3 | yes |
| 10 | 40 | +94 / −39 | +55 | +2.59 to +9.00 | -5 / -5 | -3 | yes |
| 10 | 60 | +89 / −48 | +41 | +0.40 to +7.79 | +5 / -7 | +1 | no |

The next table counts words passing in every alignment. Both counts shared stable words. New counts stable words only for the new detector and Lost counts the reverse. New and Lost include words sometimes protected by the other detector. The next two columns restrict this to never versus always. The last columns count offsets meeting both matched control limits and adding the third limit for extra alerts in positives.

| Grid | System | Both | New | Lost | Never to all | All to never | Within / 4 | Three / 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 20 ms primary | 13 | 87 | 4 | 37 | 3 | 3 | 3 |
| 20 | 20 ms strict | 11 | 60 | 6 | 33 | 5 | 3 | 2 |
| 20 | 20 ms less restrictive | 13 | 108 | 4 | 50 | 3 | 0 | 0 |
| 10 | 20 ms primary | 15 | 91 | 6 | 35 | 5 | 3 | 3 |
| 10 | 20 ms strict | 13 | 64 | 8 | 31 | 7 | 3 | 2 |
| 10 | 20 ms less restrictive | 15 | 111 | 6 | 48 | 5 | 0 | 0 |

The same alert count may involve different clips. Each cell gives clean clips triggering at all four offsets / at least once. Starting an edit on a finer grid cannot change which alerts are issued.

| Grid | System | Ordinary | Soundalikes |
| --- | ---: | ---: | ---: |
| 20 | adaptive | 9 / 56 | 5 / 17 |
| 20 | primary | 10 / 43 | 3 / 9 |
| 10 | adaptive | 9 / 56 | 5 / 17 |
| 10 | primary | 10 / 43 | 3 / 9 |

At the original alignment, 4 of 10,610 clips had different alert sequences in batched Earlybird versus the historical stream. Over 710,968 updates the mean absolute difference in the winning score was 0.0123 and the maximum was 0.2629. The original reference uses all stored serial scores. Eight replayed serial traces matched bit for bit.

On the three new alignments, 2,353 clip views with a peak within one score unit below the threshold or higher were rerun in the serial implementation. This checked 168,296 updates. The largest observed score change on them was 0.2027. No labels were used to choose them. All other views were quiet with at least a one-unit margin in the batch result. This empirical guard cannot prove that a serial replay of every quiet view would add no alerts.

## Development and checks

Two checkpoints of one training run. Each cell gives passes of 764 · ordinary / similar false alerts at the development primary limits. The loss is the training loss at that epoch. Only epoch eight was selected across all 18 locked choices. The epoch twelve detector was never run on test.

| Epoch | Loss | Decision ms | 100 ms | 250 ms | 500 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 0.01504 | 20 | 130 · 14 / 2 | 526 · 16 / 6 | 581 · 14 / 5 |
| 8 | 0.01504 | 80 | 89 · 13 / 5 | 514 · 12 / 6 | 587 · 14 / 4 |
| 12 | 0.00808 | 20 | 92 · 14 / 2 | 418 · 16 / 2 | 465 · 14 / 2 |
| 12 | 0.00808 | 80 | 95 · 14 / 3 | 405 · 16 / 2 | 457 · 14 / 3 |

Primary settings. Adaptive ends use an activity threshold followed by padding in milliseconds. Fixed ones give only the extension. The saved selection contains full precision.

| Delay | Decision ms | Rule | Smoothing | Class penalty | Threshold | End rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 20 | opening | 0.22 | 1.0 | 6.250745 | -3 / 80 |
| 250 | 20 | deadline | 0.22 | 1.0 | 5.309986 | 1 / 160 |
| 500 | 20 | late | 0.22 | 1.0 | 5.321589 | 1 / 160 |
| 100 | 80 | mixed | 0.0 | 1.0 | 4.612749 | -3 / 80 |
| 250 | 80 | middle | 0.0 | 1.0 | 5.311105 | 1 / 160 |
| 500 | 80 | late | 0.22 | 2.0 | 3.835893 | 1 / 160 |

One NVIDIA H100 80GB HBM3 completed 6,612 updates. The worker recorded 774.98 seconds including 132.28 before the first training phase. Peak allocation was 51.07 decimal GB. The classifier has 1,965,210 parameters and the encoder blocks have 604,545,024. The convolutional front end stayed fixed.

Checks covered 54 result files. Each primary edited clip with any alert was re-rendered from PCM at each grid. Clips repeat across rows.

| Grid / delay | Clips | Alerts | Samples checked |
| --- | ---: | ---: | ---: |
| 20 / 100 | 600 | 627 | 48,143,837 |
| 10 / 100 | 600 | 627 | 48,143,837 |
| 20 / 250 | 706 | 747 | 56,676,796 |
| 10 / 250 | 706 | 747 | 56,676,796 |
| 20 / 500 | 710 | 757 | 56,823,677 |
| 10 / 500 | 710 | 757 | 56,823,677 |

Selection SHA-256 `b2bbb708c119217313795c0555ca54360809ec0eb64c92de59b16edf6192c62c`. The [replay guide](CADENCE20_REPLAY.md) describes file verification and the CPU-only workflow.
