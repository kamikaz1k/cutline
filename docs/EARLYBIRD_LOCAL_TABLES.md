# Earlybird local pilot · measurements

All results are from the Mac. Each target needs its own matching alert. Strict coverage hides the entire word. First allowed includes strict successes and also allows just the opening sound. Both require hiding the end. Exposed time sums all target audio left audible by the first matching edit, including any permitted opening sounds. A missing first boundary requires strict coverage.

The three cohorts below overlap. Do not add their counts. The main results use one frozen gate and a fixed 240 ms forward mute. Each decision pays its measured timing, a 20 ms playback guard and rounding to 20 ms output blocks.

## All 10,610 isolated clips · 938 timed targets

| Delay | Method | Strict | First allowed | Exposed | Ordinary muted | Similar muted |
| --- | --- | --- | --- | --- | --- | --- |
| 100 ms | Earlybird detector | 0 (0.0%) | 5 (0.5%) | 242.84 s | 9.56 s | 4.32 s |
| 100 ms | Nemotron | 1 (0.1%) | 7 (0.7%) | 258.14 s | 6.86 s | 3.00 s |
| 250 ms | Earlybird detector | 83 (8.8%) | 532 (56.7%) | 148.66 s | 15.00 s | 6.88 s |
| 250 ms | Nemotron | 10 (1.1%) | 387 (41.3%) | 155.66 s | 10.58 s | 4.54 s |
| 500 ms | Earlybird detector | 598 (63.8%) | 610 (65.0%) | 101.16 s | 23.04 s | 10.40 s |
| 500 ms | Nemotron | 721 (76.9%) | 739 (78.8%) | 55.52 s | 16.50 s | 7.60 s |

### Paired difference in first-allowed coverage

| Delay | Both | Only Earlybird | Only Nemotron | Neither | Gap, points | 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| 100 ms | 0 | 5 | 7 | 926 | -0.21 | -0.98 to +0.41 |
| 250 ms | 305 | 227 | 82 | 324 | +15.46 | +11.57 to +19.56 |
| 500 ms | 563 | 47 | 176 | 152 | -13.75 | -17.30 to -10.35 |

Earlybird minus Nemotron in percentage points. The intervals resample 107 recordings with replacement 5,000 times, retaining the two methods’ results together for each word. The intervals describe this sample. They do not account for all prior experiments or alignment errors.

### Processing cost and time to alert

| Method | Step p50 | p95 | p99 | Over 80 ms | Throughput | Alert p50 | p95 | Matches |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Earlybird detector | 2.37 | 4.79 | 6.58 | 41 | 24.3× | 263.2 | 501.8 | 656 |
| Nemotron | 9.48 | 11.67 | 13.89 | 21 | 7.0× | 349.8 | 909.3 | 877 |

All times in ms. A step processes 80 ms of new input after an initial 20 ms prefix. Throughput divides actual audio duration by total detector time, charging the extra silence at clip ends. It excludes file reads, model loading and the audio device. Alert time includes the speech needed to recognize a matched word, processing and any queue. Unrecognized words are excluded from alert percentiles.

Across the 653 words matched by both, the median paired difference in alert time was -86.1 ms for Earlybird minus Nemotron.

### Prerecorded audio on a warm Mac

| Method | Prefill p50 | p95 | p99 | Under 100 ms | Late clips | Worst gap |
| --- | --- | --- | --- | --- | --- | --- |
| Earlybird detector | 17.28 | 34.09 | 44.51 | 10,596 | 1 | 15.0 |
| Nemotron | 65.81 | 75.31 | 86.56 | 10,573 | 1 | 147.4 |

The detector first scans 500 ms of already decoded audio. Playback then starts and the detector can read up to one second ahead. Late clips missed at least one subsequent processing deadline. Times are in ms. This is a scheduling simulation using measured steps. These startup times exclude data transfer and audio decoding and cannot be used for live input.

### False alerts on controls

| Speech | Hours | Earlybird | Nemotron | Earlybird/h | Nemotron/h | 95% gap/h |
| --- | --- | --- | --- | --- | --- | --- |
| ordinary | 10.36 | 34 | 26 | 3.28 | 2.51 | -0.60 to +2.11 |
| confusable | 1.88 | 16 | 13 | 8.53 | 6.93 | -3.25 to +6.29 |

Thresholds were fixed on development speech. Equal development budgets need not yield equal test rates. A paired bootstrap resamples recordings within each control set.

### Timing sensitivity

| Delay, ms | Method | First −40 ms | Estimated | First +40 ms | Cost 0 ms | Cost 8 ms | Cost 20 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Earlybird detector | 1 | 5 | 67 | 15 | 5 | 5 |
| 100 | Nemotron | 3 | 7 | 22 | 14 | 7 | 7 |
| 250 | Earlybird detector | 403 | 532 | 568 | 532 | 532 | 479 |
| 250 | Nemotron | 155 | 387 | 560 | 433 | 433 | 303 |
| 500 | Earlybird detector | 608 | 610 | 615 | 613 | 610 | 610 |
| 500 | Nemotron | 735 | 739 | 755 | 748 | 739 | 739 |

The first three counts move only the estimated first-phoneme transition, retaining the measured compute clock. The last three keep the transition unchanged and substitute the same fixed processing time per decision. No signals are regenerated.

### Does the first sound estimate change the result?

| Delay | Method | Agreeing words | Word only | Context | Both F forms | Other words |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | Earlybird detector | 263 | 1 | 0 | 4 (0.8%) | 1 (0.2%) |
| 100 | Nemotron | 263 | 1 | 1 | 1 (0.2%) | 6 (1.4%) |
| 250 | Earlybird detector | 263 | 172 | 169 | 315 (61.9%) | 217 (50.6%) |
| 250 | Nemotron | 263 | 110 | 112 | 212 (41.7%) | 175 (40.8%) |
| 500 | Earlybird detector | 263 | 192 | 192 | 361 (70.9%) | 249 (58.0%) |
| 500 | Nemotron | 263 | 222 | 222 | 428 (84.1%) | 311 (72.5%) |

For the agreement check, the isolated and full-clip alignments must place both word endpoints within 80 ms and the phoneme transition within 40 ms, with both transitions inside the original word. Word only and Context use the same agreed words and alert, changing just the first-sound cutoff. Both alignment methods use PocketSphinx. The last two columns split the entire test by pronunciation, using the original cutoff. These are timing proxies, not human judgments of recognizability.

### Where the first edit failed or succeeded

| Delay, ms | Method | No match | Late | Short | Both failures | Strict | First only |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Earlybird detector | 282 | 627 | 1 | 23 | 0 | 5 |
| 250 | Earlybird detector | 282 | 100 | 22 | 2 | 83 | 449 |
| 500 | Earlybird detector | 282 | 22 | 24 | 0 | 598 | 12 |
| 100 | Nemotron | 61 | 855 | 3 | 12 | 1 | 6 |
| 250 | Nemotron | 61 | 475 | 10 | 5 | 10 | 377 |
| 500 | Nemotron | 61 | 123 | 15 | 0 | 721 | 18 |

### First-allowed counts by word

| Word | Targets | E 100 | N 100 | E 250 | N 250 | E 500 | N 500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| asshole | 11 | 0 | 0 | 3 | 2 | 4 | 6 |
| bitch | 45 | 0 | 0 | 5 | 0 | 16 | 16 |
| damn | 78 | 1 | 0 | 30 | 8 | 39 | 43 |
| fuck | 192 | 2 | 1 | 107 | 87 | 120 | 152 |
| fucking | 317 | 2 | 0 | 208 | 125 | 241 | 276 |
| shit | 295 | 0 | 6 | 179 | 165 | 190 | 246 |

E is Earlybird and N is Nemotron. The two forms of the F-word use the same recognition class.

### Mute duration alone

| Method | End | 100 | 250 | 500 | Ordinary, s | Similar, s | Extra, s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Earlybird | fixed | 5 | 532 | 610 | 15.00 | 6.88 | 121.70 |
| Earlybird | long | 6 | 553 | 633 | 19.28 | 8.96 | 209.00 |
| Earlybird | adaptive | 6 | 551 | 631 | 15.24 | 7.12 | 131.32 |
| Nemotron | fixed | 7 | 387 | 739 | 10.58 | 4.54 | 208.38 |
| Nemotron | long | 9 | 396 | 752 | 13.98 | 6.14 | 320.58 |

These counts reuse the same initial alerts. Fixed holds 240 ms and long holds 400 ms. Adaptive can extend a 240 ms hold using later same-class word activity only if the edit can still be joined. The three duration columns use 250 ms playback delay. Extra is time outside marked words in timed target clips, excluding the two control groups.

### Optional playback settings

| Setting | Delay, ms | Fixed | Adaptive | Ordinary/h | Similar errors | Exposed, s |
| --- | --- | --- | --- | --- | --- | --- |
| delay100_f20 | 100 | 86 | 94 | 2.51 | 9 | 257.02 |
| delay250_f20 | 250 | 532 | 551 | 3.28 | 16 | 147.16 |
| delay500_f20 | 500 | 647 | 658 | 3.19 | 14 | 93.72 |
| delay100_f48 | 100 | 143 | 164 | 5.70 | 24 | 224.78 |
| delay250_f48 | 250 | 612 | 645 | 6.08 | 22 | 117.46 |
| delay500_f48 | 500 | 713 | 734 | 5.31 | 22 | 67.54 |
| guarded | 250 | 467 | 479 | 2.41 | 11 | 173.56 |

Each row uses the same detector and a separate decision threshold selected for its delay. The suffix f20 or f48 specifies the allowed count over 8.14 development hours. Guarded also caps similar errors at nine on development. These simulations reuse the measured service times of one live gate and do not imply simultaneous operation. Exposed seconds use adaptive edits.

### What remains audible in playback

| Delay, ms | Method | Fully hidden | Opening only | Partial leak | Fully audible | Exposed, s | Past first, s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Earlybird | 1 | 5 | 565 | 367 | 242.50 | 135.96 |
| 100 | Earlybird adaptive | 2 | 93 | 343 | 500 | 256.68 | 152.80 |
| 100 | Nemotron | 2 | 6 | 543 | 387 | 257.14 | 151.38 |
| 250 | Earlybird | 84 | 450 | 105 | 299 | 148.16 | 75.65 |
| 250 | Earlybird adaptive | 90 | 463 | 86 | 299 | 146.50 | 74.00 |
| 250 | Nemotron | 13 | 375 | 369 | 181 | 154.76 | 63.23 |
| 500 | Earlybird | 600 | 12 | 46 | 280 | 100.56 | 66.85 |
| 500 | Earlybird adaptive | 648 | 11 | 11 | 268 | 93.50 | 61.60 |
| 500 | Nemotron | 723 | 18 | 96 | 101 | 54.82 | 34.32 |

The four word counts are mutually exclusive. This playback check unions every cut, so an accidental overlap can hide a word even when the detector failed to identify it. Exposed counts all remaining target audio. Past first excludes the allowed initial phoneme. Adaptive uses the delay-specific f20 setting and conditional extensions. The main comparison above still requires the first correct alert.

## Original 3,240-clip subset · 385 targets

| Delay, ms | Method | Strict | First allowed | Exposed | Ordinary errors | Similar errors |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | New detector | 0 (0.0%) | 2 (0.5%) | 104.18 s | 11 | 4 |
| 100 | Stock Earlybird | 3 (0.8%) | 32 (8.3%) | 99.54 s | 17 | 4 |
| 100 | Nemotron | 0 (0.0%) | 4 (1.0%) | 109.38 s | 9 | 3 |
| 250 | New detector | 27 (7.0%) | 220 (57.1%) | 64.42 s | 11 | 4 |
| 250 | Stock Earlybird | 67 (17.4%) | 176 (45.7%) | 58.56 s | 17 | 4 |
| 250 | Nemotron | 6 (1.6%) | 175 (45.5%) | 63.02 s | 9 | 3 |
| 500 | New detector | 246 (63.9%) | 252 (65.5%) | 43.66 s | 11 | 4 |
| 500 | Stock Earlybird | 271 (70.4%) | 286 (74.3%) | 26.54 s | 17 | 4 |
| 500 | Nemotron | 311 (80.8%) | 320 (83.1%) | 19.50 s | 9 | 3 |

These are the same first 3,240 isolated clips in the exact order of the original stock comparison. The stock recognizer has a decoder and a different runtime. The comparison combines architecture, training and implementation changes.

### Comparing the alternative to the original pilot estimate

| Delay, ms | Stock | Specific | Extended | Gap, points | Exposed, s | Ordinary | Similar |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | 32 | 29 | 32 | +0.00 | 113.22 | 13 | 2 |
| 250 | 176 | 220 | 228 | +13.51 | 63.78 | 11 | 4 |
| 500 | 286 | 270 | 273 | -3.38 | 40.50 | 11 | 4 |

All counts allow the first sound. Specific and Extended use the separate f20 rule for each delay, before and after conditional extensions. The gap and exposure describe the extended setting relative to stock coverage and its own audible target seconds. The final two columns count false alerts for that delay-specific rule.

| Method | Step p50, ms | Step p95, ms | Speed | Equal 100 | Equal 250 | Equal 500 |
| --- | --- | --- | --- | --- | --- | --- |
| New detector | 1.85 | 4.23 | 29.9× | 2 | 220 | 252 |
| Stock Earlybird | 17.07 | 85.79 | 2.3× | 46 | 231 | 304 |
| Nemotron | 9.43 | 11.47 | 7.1× | 4 | 193 | 320 |

Speed uses recorded inference time. The equal columns allow an artificial 8 ms per step for all three detectors, holding each one's original alerts fixed. This helps distinguish faster processing from decisions made on less speech. All three counts allow the first sound.

## Continuous 19-minute replay · 116 targets

| Delay, ms | Method | Strict | First allowed | Exposed | Controls muted | Outside targets |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | New detector | 0 (0.0%) | 1 (0.9%) | 31.06 s | 0.84 s | 15.36 s |
| 100 | Stock Earlybird | 0 (0.0%) | 3 (2.6%) | 33.26 s | 1.44 s | 14.32 s |
| 100 | Nemotron | 0 (0.0%) | 0 (0.0%) | 33.24 s | 2.02 s | 26.28 s |
| 250 | New detector | 9 (7.8%) | 55 (47.4%) | 20.87 s | 1.12 s | 16.97 s |
| 250 | Stock Earlybird | 10 (8.6%) | 33 (28.4%) | 24.45 s | 2.08 s | 19.01 s |
| 250 | Nemotron | 0 (0.0%) | 22 (19.0%) | 22.40 s | 2.52 s | 32.82 s |
| 500 | New detector | 66 (56.9%) | 67 (57.8%) | 14.26 s | 1.64 s | 29.76 s |
| 500 | Stock Earlybird | 60 (51.7%) | 70 (60.3%) | 14.12 s | 3.04 s | 32.22 s |
| 500 | Nemotron | 79 (68.1%) | 83 (71.6%) | 6.98 s | 3.28 s | 46.24 s |

The detectors share a PCM checksum. The continuous stream preserves history and has varied word phases. The controls here are short excerpts. Use the long isolated controls for hourly rates. Outside targets includes control audio and surrounding speech on positive clips.

The detector’s median and p99 processing times were 5.08 and 11.18 ms. The archived Nemotron times were 15.76 and 81.96 ms. The runs took place at different times and under different system loads. They are measurements of the Mac implementations.

| Delay, ms | Common | Common extended | Specific | Specific extended | Specific extended controls |
| --- | --- | --- | --- | --- | --- |
| 100 | 1 | 1 | 3 | 4 | 0.94 s |
| 250 | 55 | 59 | 55 | 59 | 1.28 s |
| 500 | 67 | 71 | 72 | 73 | 1.74 s |

### What remains audible in playback

| Delay, ms | Method | Fully hidden | Opening only | Partial leak | Fully audible | Exposed, s | Past first, s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Earlybird | 0 | 1 | 55 | 60 | 31.06 | 19.05 |
| 100 | Earlybird adaptive | 0 | 4 | 36 | 76 | 33.40 | 21.52 |
| 100 | Nemotron | 1 | 0 | 51 | 64 | 33.00 | 21.09 |
| 250 | Earlybird | 9 | 46 | 17 | 44 | 20.87 | 12.16 |
| 250 | Earlybird adaptive | 11 | 48 | 13 | 44 | 20.65 | 11.94 |
| 250 | Nemotron | 1 | 22 | 65 | 28 | 22.16 | 11.18 |
| 500 | Earlybird | 66 | 1 | 7 | 42 | 14.26 | 10.81 |
| 500 | Earlybird adaptive | 71 | 2 | 0 | 43 | 14.10 | 10.31 |
| 500 | Nemotron | 80 | 4 | 20 | 12 | 6.78 | 4.14 |

The four word counts are mutually exclusive. This playback check unions every cut, so an accidental overlap can hide a word even when the detector failed to identify it. Exposed counts all remaining target audio. Past first excludes the allowed initial phoneme. Adaptive uses the delay-specific f20 setting and conditional extensions. The main comparison above still requires the first correct alert.

### Separating recognition from compute time

On the 72 targets matched by both detectors, the median paired difference in audio consumed before an alert was -80.0 ms. The median paired difference including scheduling and processing was -92.0 ms. Both figures are Earlybird minus Nemotron. The medians do not necessarily add.

| Delay, ms | Earlybird strict | Earlybird first allowed | Nemotron strict | Nemotron first allowed |
| --- | --- | --- | --- | --- |
| 100 | 0 | 1 | 0 | 0 |
| 250 | 10 | 57 | 1 | 39 |
| 500 | 66 | 67 | 81 | 84 |

This sensitivity substitutes 8 ms for every update and leaves every alert on its original input tick. It removes waiting and throughput differences. It does not change which words a model heard.

### Continuous replay at different update intervals

| Step | Cost | Speed | Matched | 100 | 250 | 500 | Alt 100 | Alt 250 | Alt 500 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 80 | 3.85 | 20.6× | 74 | 1 | 57 | 67 | 4 | 61 | 73 |
| 40 | 4.11 | 9.8× | 75 | 1 | 57 | 63 | 7 | 63 | 71 |
| 20 | 4.33 | 4.4× | 82 | 3 | 57 | 70 | 7 | 63 | 76 |

One uninterrupted detector per row, using the same recording as the paced test above. The queue simulates the real arrival schedule with measured serial inference costs. Step is audio per update and cost is median processing per update, both in ms. The main columns use one common rule with a fixed hold. The Alt columns use separate delay-specific rules and conditional extensions. Thresholds were chosen on development for each clock.

## Development · 764 targets

| Run | Epoch | 100 | 250 | 500 | Ordinary | Similar | Exposed, s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Nemotron | — | 5 | 354 | 630 | 20 | 9 | 114.84 |
| 1 · Joint | 8 | 7 | 468 | 539 | 20 | 17 | 106.60 |
| 2 · Later only | 10 | 7 | 394 | 550 | 20 | 20 | 117.16 |
| 3 · Teacher | 12 | 15 | 462 | 545 | 20 | 17 | 103.38 |
| 4 · Varied timing | 9 | 69 | 509 | 543 | 20 | 15 | 92.84 |
| 5 · Two layers tuned | 2 | 6 | 526 | 567 | 20 | 15 | 92.24 |

The development comparison assumes 8 ms service time for every step. Coverage permits the first sound, uses a common rule per row and keeps the fixed 240 ms hold. Ordinary and similar columns count alerts. Exposure is at 250 ms. This is the selection set.

### Shorter input updates on development

| Step, ms | 100 | 250 | 500 | Similar | 250 at 20 ms cost | Specific 100 | Extended 100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 80 | 6 | 526 | 567 | 15 | 492 | 106 | 122 |
| 40 | 8 | 520 | 547 | 20 | 502 | 124 | 157 |
| 20 | 57 | 507 | 552 | 20 | 491 | 130 | 155 |

The shorter intervals double or quadruple decisions per second. All use the original 80 and 160 ms temporal history spacing. The last two columns use a gate selected specifically for 100 ms, with the same 20 ordinary-alert budget. These are development results only.

## How much playback delay buys the same coverage?

This post-lock diagnostic replays the actual alert times at 25 ms intervals. Each device clock, detection rule, class, edit end and false-alert count stays fixed. Extra lead can rescue late starts. It cannot recover a word without an alert or cover an ending that the fixed hold misses. Equal pass counts can correspond to different words and different amounts of audible speech.

| Delay | E clips | N clips | E stream | N stream | Strict E clips | Strict N clips | Strict E stream | Strict N stream |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | 1 | 2 | 0 | 0 | 0 | 1 | 0 | 0 |
| 75 | 2 | 4 | 0 | 0 | 0 | 1 | 0 | 0 |
| 100 | 5 | 7 | 1 | 0 | 0 | 1 | 0 | 0 |
| 125 | 65 | 14 | 2 | 0 | 1 | 1 | 0 | 0 |
| 150 | 141 | 31 | 10 | 1 | 1 | 3 | 0 | 0 |
| 175 | 239 | 62 | 22 | 3 | 1 | 3 | 0 | 0 |
| 200 | 319 | 110 | 32 | 8 | 1 | 3 | 0 | 0 |
| 225 | 477 | 185 | 46 | 14 | 83 | 10 | 4 | 0 |
| 250 | 532 | 387 | 55 | 22 | 83 | 10 | 9 | 0 |
| 275 | 558 | 503 | 58 | 37 | 83 | 10 | 18 | 1 |
| 300 | 569 | 588 | 62 | 48 | 391 | 162 | 24 | 3 |
| 325 | 580 | 635 | 62 | 63 | 391 | 162 | 32 | 9 |
| 350 | 583 | 695 | 63 | 71 | 391 | 162 | 47 | 17 |
| 375 | 591 | 718 | 66 | 73 | 560 | 628 | 53 | 35 |
| 400 | 596 | 727 | 66 | 77 | 560 | 629 | 58 | 47 |
| 425 | 605 | 729 | 67 | 79 | 560 | 629 | 59 | 61 |
| 450 | 608 | 734 | 67 | 80 | 598 | 693 | 63 | 71 |
| 475 | 609 | 738 | 67 | 81 | 598 | 721 | 65 | 78 |
| 500 | 610 | 739 | 67 | 83 | 598 | 721 | 66 | 79 |

Delay is in ms. E means Earlybird and N means Nemotron. The clips contain 938 targets and the continuous stream 116. The first four result columns allow the first sound. Changes within a few tens of milliseconds can reflect automated alignment and playback block rounding. Intermediate delays describe estimated coverage from traces. They are not new deployment profiles.

## How much speech could the model hear by the deadline?

| Delay, ms | Aligned | None after first | At least 20 ms | At least 40 ms | Median, ms |
| --- | --- | --- | --- | --- | --- |
| 100 | 930 | 209 | 599 | 369 | 30 |
| 250 | 930 | 0 | 930 | 930 | 170 |
| 500 | 930 | 0 | 930 | 930 | 210 |

For each aligned word, use the last 80 ms update that could still start a cut by the end of the first sound. Charge the recorded Earlybird processing time, queue, guard and block rounding. Count the target audio between that first transition and the cutoff, stopping at the word end. The median includes zeros. This describes the input available even if the detector stayed silent. An initial sound can itself provide useful evidence.

### Did we recover the words in the original estimate?

| Delay | Tuned version | Stock | Kept | Lost | Forecast wins | Other wins | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Common | 32 | 1 | 31 | 1 / 60 | 0 | 2 |
| 100 | Adaptive | 32 | 12 | 20 | 7 / 60 | 13 | 32 |
| 250 | Common | 176 | 134 | 42 | 40 / 76 | 46 | 220 |
| 250 | Adaptive | 176 | 134 | 42 | 41 / 76 | 53 | 228 |

On the original 385-word subset, the [estimate](EARLYBIRD_PILOT.md) identified stock misses a hypothetical alert one update earlier could catch with later confirmation. Forecast wins counts actual successes among those candidates. Other wins were outside that group. The total equals kept plus both kinds of win. The models run independently. A recovered word can reflect recognition, processing speed, the decision rule or mute duration.

## Can another recognizer cover the remaining words?

Exploratory playback only. Combine all saved mutes without knowing which words the other system missed. Each system keeps its own recorded schedule. Running both at once could cost more time and memory. No speedup or joint deployment is implied.

### 3,240 clips · 385 words · 3.08 ordinary hours

| Delay | Player | Allowed | Fully audible | Past first, s | Saved | Partial | Clean cuts | Clean, s | Similar, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 250 | Tuned | 220 | 122 | 32.15 | — | — | 11 | 4.90 | 1.68 |
| 250 | Nemotron | 175 | 58 | 23.46 | — | — | 9 | 3.92 | 0.90 |
| 250 | Stock | 177 | 80 | 27.31 | — | — | 17 | 6.24 | 1.10 |
| 250 | Tuned + Nemotron | 266 | 42 | 16.04 | 37 | 43 | 19 | 8.44 | 2.58 |
| 250 | Tuned + stock | 265 | 49 | 16.40 | 31 | 42 | 25 | 9.88 | 2.58 |
| 500 | Tuned | 252 | 114 | 28.69 | — | — | 11 | 7.54 | 2.64 |
| 500 | Nemotron | 321 | 28 | 11.45 | — | — | 9 | 6.06 | 1.48 |
| 500 | Stock | 286 | 65 | 16.93 | — | — | 17 | 10.20 | 2.14 |
| 500 | Tuned + Nemotron | 335 | 26 | 9.06 | 71 | 17 | 19 | 12.98 | 4.12 |
| 500 | Tuned + stock | 323 | 44 | 11.31 | 61 | 9 | 25 | 15.74 | 4.32 |

### 10,610 clips · 938 words · 10.36 ordinary hours

| Delay | Player | Allowed | Fully audible | Past first, s | Saved | Partial | Clean cuts | Clean, s | Similar, s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 250 | Tuned | 534 | 299 | 75.65 | — | — | 34 | 15.00 | 6.88 |
| 250 | Nemotron | 388 | 181 | 63.23 | — | — | 24 | 10.58 | 4.54 |
| 250 | Tuned + Nemotron | 625 | 131 | 43.08 | 67 | 101 | 54 | 24.46 | 9.72 |
| 500 | Tuned | 612 | 280 | 66.85 | — | — | 34 | 23.04 | 10.40 |
| 500 | Nemotron | 741 | 101 | 34.32 | — | — | 25 | 16.50 | 7.60 |
| 500 | Tuned + Nemotron | 789 | 82 | 26.12 | 149 | 49 | 55 | 37.44 | 15.06 |

Allowed includes a fully hidden word or just the first sound audible after combining all cuts. A neighboring mute can therefore count here. Saved and Partial track only words that the tuned detector left completely audible. Saved means the combination now covers at least the portion after the first sound. Partial means it removes some audio but still leaks part of the word. Clean cuts count separate interruptions after merging touching edits. The stock decoder is available on the smaller subset only.

### Paired playback differences across 938 words

| Delay | Fully audible, points | 95% interval | Past first, ms | 95% interval | All exposed, ms | 95% interval |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | -2.13 | -7.21 to +2.75 | -16.44 | -23.19 to -10.01 | -15.61 | -22.26 to -9.22 |
| 250 | +12.58 | +9.10 to +16.02 | +13.24 | +4.64 to +21.72 | -7.04 | -18.61 to +4.36 |
| 500 | +19.08 | +15.56 to +22.62 | +34.68 | +25.30 to +44.61 | +48.76 | +35.83 to +61.62 |

Earlybird minus Nemotron using the two individual players with the primary rules. Positive numbers mean more audible speech from Earlybird. Time is the average per marked word, including zeros. The intervals use 5,000 paired draws of the 107 recordings, keeping all of each recording’s words together. A shorter total leak can coexist with more fully audible words or more leaked speech past the opening sound.

## How much does the update clock matter?

This exploratory check resamples the saved 20 ms detector scores at four possible starts for an 80 ms clock. The temporal layers use the same 80 and 160 ms history spacing. Smoothing and cooldown start over for each sampled stream. The regular 80 ms rule stays fixed, with 8 ms processing time and a fixed 240 ms hold. The specific 100 column alone uses the separate 100 ms rule.

| Speech | First tick | 100 | Specific 100 | Strict 250 | 250 | 500 | Controls |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Development | 20 | 7 | 105 | 95 | 525 | 568 | 21 / 15 |
| Development | 40 | 5 | 108 | 152 | 511 | 562 | 21 / 22 |
| Development | 60 | 5 | 86 | 229 | 503 | 552 | 28 / 22 |
| Development | 80 | 5 | 111 | 46 | 536 | 580 | 28 / 20 |
| Continuous | 20 | 1 | 3 | 10 | 57 | 67 | 1.16 s |
| Continuous | 40 | 0 | 9 | 13 | 58 | 72 | 1.68 s |
| Continuous | 60 | 0 | 7 | 15 | 57 | 70 | 1.14 s |
| Continuous | 80 | 0 | 5 | 10 | 55 | 67 | 1.10 s |

Times are in ms. Controls show ordinary / similar alert counts for development and total muted control seconds on the continuous stream, using the common rule. The 20 ms first tick replicated every primary alert on the continuous stream. On development the denser computation changes some decisions near threshold, so the first row is a cross-check rather than an exact reproduction.

| Speech | Delay, ms | Targets | All four | Some | None |
| --- | --- | --- | --- | --- | --- |
| Development | 100 | 764 | 1 | 12 | 751 |
| Development | 250 | 764 | 429 | 160 | 175 |
| Development | 500 | 764 | 501 | 118 | 145 |
| Continuous | 100 | 116 | 0 | 1 | 115 |
| Continuous | 250 | 116 | 44 | 25 | 47 |
| Continuous | 500 | 116 | 57 | 24 | 35 |

Each word is counted once. The last three columns count words with a successful first-sound edit at every clock offset, some offsets or no offsets. Repeated phases of a word are dependent. This check varies when the detector can decide. The earlier timing sensitivity varies where the first sound ends.

## Sensitivity to related recordings

| Delay | Covered, pp | Fully audible, pp | Past first, ms | Mean E | Mean N | Omit three E | Omit three N |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | -1.2 to +0.2 | -8.9 to +5.2 | -24.8 to -10.2 | 0.1% | 1.2% | 1 (0.3%) | 5 (1.4%) |
| 250 | +10.6 to +20.8 | +7.8 to +16.4 | +2.9 to +22.7 | 61.0% | 41.5% | 232 (63.6%) | 170 (46.6%) |
| 500 | -17.6 to -8.9 | +14.1 to +22.6 | +22.7 to +44.0 | 66.4% | 74.9% | 251 (68.8%) | 298 (81.6%) |

The first three result columns are paired 95% intervals for Earlybird minus Nemotron. They resample the 34 linked groups of recordings with timed targets 5,000 times. Coverage allows the first sound. The next two columns count each group equally. The last two omit all 573 words belonging to the largest three groups. E means Earlybird and N means Nemotron.

Group links come from the existing [split audit](PODCAST_SPLIT_AUDIT.md). They are evidence of related recordings and cannot prove every speaker is distinct. These checks are exploratory and reuse the same speech.

## Transfer beyond the podcast clips

| Speech | Model | Words | Aligned | Matched | 100 | 250 | 500 | Clean h | Errors | Errors/h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DC interviews | Earlybird | 172 | 158 | 92 | 0 / 0 | 14 / 68 | 79 / 80 | 2.20 | 10 | 4.55 |
| DC interviews | Nemotron | 172 | 158 | 143 | 0 / 0 | 2 / 57 | 121 / 127 | 2.20 | 19 | 8.65 |
| Read speech | Earlybird | 137 | 136 | 54 | 0 / 1 | 10 / 35 | 50 / 51 | 0.86 | 3 | 3.51 |
| Read speech | Nemotron | 137 | 136 | 70 | 0 / 0 | 1 / 16 | 35 / 39 | 0.86 | 0 | 0.00 |
| Complete calls | Earlybird | 16 | 16 | 5 | 0 / 0 | 2 / 2 | 4 / 4 | 3.35 | 12 | 3.58 |
| Complete calls | Nemotron | 16 | 16 | 10 | 0 / 0 | 0 / 1 | 5 / 5 | 3.35 | 22 | 6.56 |
| Clean narration | Earlybird | 0 | 0 | 0 | — | — | — | 5.40 | 10 | 1.85 |
| Clean narration | Nemotron | 0 | 0 | 0 | — | — | — | 5.40 | 6 | 1.11 |

Each timing cell gives strict passes / first sound allowed. A missing transition requires strict coverage. The same primary gate, 240 ms hold and 8 ms fixed charge apply throughout. This exploratory check uses batched causal Earlybird speech features and the saved Nemotron alerts. The 80 ms decision clock and cooldown run continuously through each call. Processing speed is outside the comparison.

### What would play on these recordings?

| Speech | Model | Delay, ms | Fully muted | Opening only | Partial | Entirely audible | Past opening, s | Clean s/h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DC interviews | Earlybird | 250 | 16 | 53 | 17 | 86 | 16.34 | 2.09 |
| DC interviews | Earlybird | 500 | 80 | 1 | 13 | 78 | 14.41 | 3.19 |
| DC interviews | Nemotron | 250 | 6 | 55 | 67 | 44 | 12.22 | 3.98 |
| DC interviews | Nemotron | 500 | 125 | 6 | 13 | 28 | 6.61 | 6.06 |
| Read speech | Earlybird | 250 | 10 | 25 | 16 | 86 | 23.28 | 1.61 |
| Read speech | Earlybird | 500 | 50 | 1 | 3 | 83 | 21.89 | 2.45 |
| Read speech | Nemotron | 250 | 1 | 15 | 21 | 100 | 26.58 | 0.00 |
| Read speech | Nemotron | 500 | 35 | 4 | 6 | 92 | 23.63 | 0.00 |
| Complete calls | Earlybird | 250 | 2 | 0 | 3 | 11 | 5.32 | 1.65 |
| Complete calls | Earlybird | 500 | 4 | 0 | 1 | 11 | 5.23 | 2.50 |
| Complete calls | Nemotron | 250 | 0 | 1 | 6 | 9 | 4.58 | 3.02 |
| Complete calls | Nemotron | 500 | 5 | 0 | 5 | 6 | 4.03 | 4.59 |

The four word counts include all overlapping edits. Past opening sums target speech that gets through after the first sound. Clean s/h counts seconds removed per hour on separate clean files.

### Word mix at 250 ms

| Speech | Subset | Words | Matched | First sound allowed | Entirely audible |
| --- | --- | --- | --- | --- | --- |
| DC interviews | damn | 24 | 6 / 17 | 1 / 0 | 20 / 13 |
| DC interviews | fuck | 27 | 16 / 25 | 11 / 9 | 12 / 4 |
| DC interviews | fucking | 7 | 6 / 7 | 6 / 0 | 1 / 1 |
| DC interviews | shit | 114 | 64 / 94 | 50 / 48 | 53 / 26 |
| DC interviews | Excluding largest interview | 63 | 27 / 47 | 16 / 12 | 38 / 23 |
| Read speech | bitch | 22 | 7 / 9 | 1 / 0 | 16 / 19 |
| Read speech | damn | 86 | 23 / 36 | 10 / 0 | 65 / 72 |
| Read speech | fuck | 29 | 24 / 25 | 24 / 16 | 5 / 9 |
| Complete calls | damn | 10 | 1 / 5 | 0 / 0 | 9 / 7 |
| Complete calls | fucking | 1 | 1 / 1 | 1 / 0 | 0 / 0 |
| Complete calls | shit | 5 | 3 / 4 | 1 / 1 | 2 / 2 |

Each pair gives Earlybird / Nemotron counts. Matched includes later alerts. The interview sensitivity row covers all words from the four other recordings and overlaps the word rows.

These four [earlier evaluation sets](DETECTION_RESULTS.md#transfer-beyond-the-podcast-sample) differ in vocabulary, number of speakers and timing quality. One interview accounts for 109 of 172 targets. The read speech repeats prompts and contains only three sound classes. The calls contain 16 targets and the narration tests false alarms only. Do not pool these counts with one another or with podcasts.

## Speech splits and local training

| Split | Clips | Recordings | Speaker groups | Hours | Timed words | Ordinary h | Similar h |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 30,768 | 1152 | 629 | 35.24 | 8,268 | 20.21 | 6.47 |
| dev | 9,196 | 244 | 114 | 10.29 | 764 | 8.14 | 1.41 |
| test | 10,610 | 261 | 136 | 13.47 | 938 | 10.36 | 1.88 |

No shared clip IDs, recording IDs, speaker groups or exact audio hashes across the three manifests. Speaker groups come from existing metadata. These checks cannot rule out repeated hosts under different IDs. Only timed words contribute to the coverage counts.

| Run | Engine | Epochs | Chosen epoch | Fit min | Dev min | Total min |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | PyTorch MPS | 12 | 8 | 3.8 | 0.6 | 4.5 |
| 2 | PyTorch MPS | 12 | 10 | 3.6 | 0.5 | 4.2 |
| 3 | PyTorch MPS | 12 | 12 | 4.8 | 0.6 | 5.5 |
| 4 | PyTorch MPS | 12 | 9 | 7.4 | 1.2 | 8.8 |
| 5 | MLX | 2 | 2 | 19.2 | 3.3 | 22.5 |

The first four rows are independent classifier fits. Run 5 starts from run 4 and also adjusts two speech layers. Times are sums of the saved epoch logs. They include the pacing used to reduce load on the Mac. Feature preparation, broader calibration and final replays are separate.

## Can weak predictions help recover misses?

Development only, 764 targets. The fixed Earlybird decision runs every 80 ms. A second classifier could review weaker ticks that the primary rule skipped. The proposed workload is a limit on additional predictions per ordinary hour, before any verifier or cooldown between proposals. Only the best class per update is eligible. A previous primary alert of that class blocks review for 720 ms.

| Reviews | Delay, ms | Ordinary | Similar | Untouched | Can touch | Strict | Allowed | +5 ms | +20 ms | +40 ms | +80 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10/h | 100 | 80 | 44 | 230 | 88 | 1 | 3 | 3 | 1 | 1 | 0 |
| 10/h | 250 | 80 | 44 | 161 | 63 | 6 | 45 | 40 | 40 | 33 | 13 |
| 10/h | 500 | 80 | 44 | 147 | 56 | 47 | 53 | 53 | 51 | 50 | 50 |
| 60/h | 100 | 488 | 243 | 230 | 148 | 3 | 18 | 18 | 11 | 9 | 5 |
| 60/h | 250 | 488 | 243 | 161 | 105 | 29 | 88 | 78 | 78 | 69 | 44 |
| 60/h | 500 | 488 | 243 | 147 | 98 | 85 | 89 | 89 | 89 | 88 | 86 |
| 600/h | 100 | 4882 | 1453 | 230 | 197 | 7 | 100 | 100 | 77 | 65 | 23 |
| 600/h | 250 | 4882 | 1453 | 161 | 141 | 101 | 132 | 125 | 125 | 123 | 106 |
| 600/h | 500 | 4882 | 1453 | 147 | 129 | 126 | 129 | 129 | 129 | 129 | 126 |
| All | 100 | 438594 | 74408 | 230 | 224 | 79 | 172 | 172 | 159 | 150 | 101 |
| All | 250 | 438594 | 74408 | 161 | 157 | 132 | 155 | 149 | 149 | 145 | 139 |
| All | 500 | 438594 | 74408 | 147 | 145 | 144 | 145 | 145 | 145 | 145 | 144 |

Ordinary and Similar count eligible ticks on clean controls. The remaining columns count previously untouched words. Can touch means a same-class proposal could mute any portion. Strict and Allowed require coverage to the end. The last columns charge extra verification time on top of 8 ms and allow the first sound. The 20 ms edit grid creates ties. These are separate per-word ceilings using the answer key. They assume perfect selection, no queuing between proposals, no conflicts with other words and no new false alarms. No verifier has been fitted.

### What happens if every weaker prediction is eligible to mute?

| Gate | Ordinary | Similar | 100 | 250 | 500 |
| --- | --- | --- | --- | --- | --- |
| Nemotron | 20 | 9 | 5 / 342 | 354 / 121 | 630 / 73 |
| Earlybird | 20 | 15 | 6 / 230 | 526 / 161 | 567 / 147 |
| Lower to 10/h | 64 | 40 | 33 / 141 | 584 / 97 | 618 / 91 |
| Lower to 60/h | 251 | 109 | 174 / 83 | 602 / 56 | 621 / 49 |
| Lower to 600/h | 2309 | 580 | 384 / 36 | 521 / 19 | 538 / 16 |

The first two numeric columns count false alerts after applying the class cooldown. Each timing cell shows first-sound passes / completely audible words out of 764. Lower settings replace the single threshold, keeping the same model and 240 ms hold. An earlier warning can expire before the end or suppress another alert, so the lower gate can reduce coverage.

[Study summary](EARLYBIRD_LOCAL.md) · [Selection rules](EARLYBIRD_LOCAL_PROTOCOL.md) · [Reproduction](EARLYBIRD_LOCAL_REPLAY.md)
