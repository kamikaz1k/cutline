# Cutline · how quickly can we recognize the right words?

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

[Try a recording](DETECTION.md) · [Measured 500 ms replay](#single-stream-replay-at-500-ms) · [Precision comparison](#did-compression-cost-accuracy) · [Other speech](#transfer-beyond-the-podcast-sample) · [Allowing the first sound](DETECTION_FIRST_SOUND.md) · [Predictive context](LATENCY.md) · [What was frozen](DETECTION_PROTOCOL.md) · [Monitor setup](DETECTION.md#follow-the-measurements) · [Earlier study](PODCAST_RESULTS.md)

Numbered notes give [local file paths](LOCAL_DEMOS.md#research-files) for the original research Mac.

**A 500 ms playback buffer gave the larger detector enough time to fully cover about 77% of marked podcast words.** With computation included, Staged + text signaled 742/938 by 500 ms using FP16 weights and 736/938 using 4-bit weights. It covered 724 and 721 completely. The results were weaker on calls and read speech. Neither version is a reliable general-purpose filter.

**If only the first sound may be heard**, the [follow-up simulation](DETECTION_FIRST_SOUND.md) gives the same 4-bit alerts credit for **387/938** at 250 ms, up from 10 fully covered. This includes 212 of 509 words beginning with /f/. The estimate falls to 7/938 at 99 ms. Small changes to the automatic timing labels have a large effect at 250 ms.

The largest timing gain came from reading the speech encoder directly. The acoustic classifier typically responded around 340 ms after onset on the input clock. The decoder usually took around 740 ms to spell a word. The first tables isolate the input clock. The [single-stream results](#single-stream-replay-at-500-ms) include processing and backlog.

## What was measured

The [NaturalVoices](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h) test sample contains **10,610 clips, 951 target occurrences and 938 valid automatic timestamps**. The 8,326 ordinary controls contain 10.357 hours of audio. A separate 1,390 similar-sounding clips contain 1.875 hours. The 894 positive clips are enriched. An overall percentage correct or precision on this mix would be misleading for ordinary shows.

- **Detected** gives credit for the correct sound class somewhere in the same short clip. The count for each class is capped by its number of reference occurrences. Two related F-word forms share one class. A matched class can still be mistimed.
- **Timed** requires an unclaimed occurrence of the same class, with the alert from onset through one second past the word's end. The five deadlines in milliseconds are measured from onset, using all 938 timed words in the denominator. An alert before the word begins gets no credit. Median and P95 use matched words only.
- **False/h** is the number of alerts on ordinary clean recordings per hour. Similar sounds and excess triggers on positive clips are separate. Different presets can have the same recall with different interruption rates.
- **Input time** ends at the last required audio sample, rounded to the 20 ms input block. A 40 ms allowance shows sensitivity to overhead. **One-stream replay** instead adds measured computation and any backlog at each step. This excludes reading files, starting the model, playback and operating-system audio routing. No new iOS performance claim follows from the Mac timings.

The study restores 27 test and 43 development clips that disagreed with the earlier recognizer screen or failed other quality checks. It keeps the original 30,768 training recordings with 8,268 target words. That training set was screened with Parakeet. Six exact spellings are in scope. The manifest audit[^file-1] and [split methodology](PODCAST_SPLIT_AUDIT.md) describe the known group boundaries. Some identities are unknown. References come from transcripts and automatic alignments. An 80 ms grid on the podcast data means small latency differences need care.

## Word detection on the input clock

[Offline Parakeet TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) found 916/951 classes (96.3%) and 915/951 literal forms, with 5 ordinary false alarms (0.48/h) and 1 similar-sound alarm. It saw entire clips. This is a reference[^file-2] for what a larger recognizer can do with future audio. It has no live latency estimate here.

The online encoder is [NVIDIA Nemotron 3.5 ASR Streaming](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) using [a pinned MLX conversion](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b/tree/e550040c0478027ed679b2b6b0d055502c103663). The 80 and 320 ms decoder rows use the first completed target spelling, even if later extended. The **closed** rows wait for a word boundary. The direct row uses frozen layers 16 and 24 with a trainable causal classifier. Strict and Balanced change only the decision threshold. Joint adds later spelling alerts while reserving part of the development budget for those alerts.

| Method | Detected / 951 | Timed / 938 | 250 | 350 | 500 | 750 | 1,000 | Median ms | P95 ms | False/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Matchbox | 336 | 335 | 0 | 20 | 291 | 334 | 335 | 440 | 586 | 1.54 |
| Decoder 80 | 834 | 820 | 0 | 0 | 21 | 490 | 765 | 740 | 1,060 | 0.19 |
| Decoder 320 | 846 | 828 | 0 | 0 | 50 | 425 | 732 | 740 | 1,140 | 0.39 |
| Closed 80 | 830 | 736 | 0 | 0 | 0 | 94 | 444 | 980 | 1,300 | 0.19 |
| Closed 320 | 844 | 719 | 0 | 0 | 0 | 80 | 353 | 1,060 | 1,380 | 0.39 |
| Direct | 849 | 838 | 19 | 722 | 824 | 833 | 838 | 340 | 420 | 8.40 |
| Strict | 622 | 614 | 4 | 361 | 610 | 613 | 614 | 340 | 420 | 0.87 |
| Joint | 907 | 895 | 18 | 706 | 813 | 844 | 885 | 340 | 820 | 7.05 |
| Balanced | 720 | 711 | 7 | 509 | 707 | 710 | 711 | 340 | 420 | 1.54 |
| Assisted | 882 | 869 | 7 | 509 | 707 | 769 | 843 | 340 | 948 | 1.64 |
| Blend | 760 | 750 | 12 | 639 | 737 | 748 | 749 | 340 | 420 | 1.54 |
| Blend + text | 886 | 873 | 12 | 639 | 737 | 787 | 854 | 340 | 900 | 1.64 |
| Staged | 809 | 799 | 13 | 641 | 744 | 797 | 799 | 340 | 580 | 2.12 |
| Staged + text | 899 | 886 | 13 | 641 | 744 | 820 | 870 | 340 | 900 | 2.22 |

The original direct classifier found **824/938 (87.8%) by 500 ms**, but its development budget of six false alarms per hour increased to **8.40/h** on test. Joint found 95.4% of all occurrences eventually, with 7.05/h. These are sensitivity settings. They interrupt ordinary speech frequently.

The original sensitivity curve included two per hour. I highlighted this point as **Balanced** after seeing that it produced the same 16 test false alarms as Matchbox. It found 707 vs 291 by 500 ms, a gain of 44.3 percentage points. The paired group bootstrap[^file-3] puts that difference at roughly +35.7 to +49.8 points. The false-alarm difference has a wide interval of about −1.38 to +1.30 per hour. Equal observed counts do not establish equivalence. Only 34 of 136 groups contain positives. The intervals omit label errors, training randomness and model selection.

### Thresholds and exploratory settings

| Budget on development, alarms/h | Detected | By 500 ms | By 500 ms with 40 ms reserved | Clean alerts | Actual /h | Similar /h |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 488 | 482 | 472 | 1 | 0.10 | 1.07 |
| 1 | 622 | 610 | 601 | 9 | 0.87 | 1.60 |
| 2 | 720 | 707 | 699 | 16 | 1.54 | 5.33 |
| 3 | 771 | 755 | 749 | 34 | 3.28 | 8.53 |
| 4 | 796 | 779 | 774 | 44 | 4.25 | 9.60 |
| 6 | 849 | 824 | 816 | 87 | 8.40 | 17.07 |

Local results under `artifacts/detection/` include the development and test curves in `early-head/curve-dev.json` and `early-head/curve-test.json`, plus the counts by word and false-alert category in `breakdown.json`.

Assisted combines Balanced and streaming spelling. Blend uses 70% of the current score and 30% of the previous one, keeping the separate two-per-hour development calibration. Blend + text adds the spelling alerts. These follow-ups were devised after viewing initial test summaries. No checkpoint or threshold was fitted on test. The same test stories have been reused. Treat changes as exploratory and check them on entirely new material before committing to them.

The spelling backstop has a cost. For Balanced → Assisted the number of alerts in excess of the reference class counts on positive clips rose from 9 to 39. For Blend → Blend + text it rose from 13 to 59. A 720 ms per-class lockout can suppress real repetitions and can allow a duplicate when the decoder commits very late. At 500 ms the main benefit comes from the direct signal. At 1 s the spelling backstop has time to help.

Blend + text caught 281/317 of the longer F-word form by 500 ms and 146/192 of its shorter counterpart. For the other words it found 245/295, 21/45, 4/11 and 40/78, respectively, in [vocabulary order](../matchbox/vocabulary.py). Rates on rare words are uncertain. Only 289/938 alerts arrived during the word itself. A short response delay does not guarantee that playback hid the beginning of the word.

### A second acoustic check

The [Staged rule](DETECTION_PROTOCOL.md#a-later-acoustic-check) checks a word again three steps later using stored features from the same encoder. The spelling-assisted version also suppresses a late transcript duplicate for 1,200 ms after an acoustic alert. The acoustic-only version recovered 49 more timed words by 750 ms than Blend at a cost of six more ordinary false alarms.

With spelling recovery, Staged reached **899/951 (94.5%)** across clips. It reached 744/938 (79.3%) at 500 ms, 820/938 (87.4%) at 750 ms and 870/938 (92.8%) at 1 s. Reserving 40 ms leaves 739, 803 and 856. The 23 triggers beyond the reference counts on positives are down from 59 for Blend + text. There were 23 ordinary false alerts, up from 17, and 12 on similar sounds, up from 11. This variant is useful for comparing a more generous buffer with the fastest direct alert. A genuinely repeated word may be suppressed by the longer duplicate window.

### Execution speed on the M1 Max

These GPU checks use one uninterrupted stream of concatenated development clips after warming the model. Timings include feature extraction, inference and synchronization. Each speed is the amount of input audio processed per second. An 80 ms update still represents 80 ms of speech even when it takes only 12 ms to compute.

| Path | Median step | P95 step | Speed | Steps over period |
| --- | ---: | ---: | ---: | ---: |
| 80 ms decoder[^file-4] | 16.64 ms | 18.04 ms | 4.76× | 0 / 1,305 |
| 320 ms decoder[^file-5] | 27.08 ms | 29.71 ms | 11.60× | 0 / 326 |
| Direct, original attention[^file-6] | 16.32 ms | 16.84 ms | 4.90× | 0 / 1,305 |
| Direct, cached projections[^file-7] | 11.52 ms | 12.37 ms | 6.87× | 0 / 1,305 |
| Joint, cached projections[^file-8] | 12.10 ms | 13.54 ms | 6.49× | 0 / 1,305 |

Changing future PCM after the claimed input boundary produced zero difference in the earlier outputs for both step sizes. On 32 development recordings for each step size, the original bounded decoder and the batched decoder produced the same target alerts, despite some differences in other subwords. With 80 ms updates the first decision takes 20 ms of input, then 80 ms more per decision. For 320 ms the first block takes 260 ms. Charging the conservative extra 80 ms throughout leaves only 1 and 9 correctly spelled words, respectively, within 500 ms.

## Distillation and training cost

All three training runs used this Mac's GPU with PyTorch MPS. The large detector[^file-9] keeps the 637,991,968 speech-model parameters frozen. Its 537,138 new parameters read two cached layers and estimate which class began 3–5, 6–8 or 9–11 encoder frames ago. Computing those training representations once took 562 seconds for 35.24 hours of selected speech. The training loop then needed about three minutes, with no further speech encoder passes. The original 74,118-parameter MatchboxNet remains a separate baseline.

The small detectors use eight 10 ms spectra per model step. They are trained from scratch on the same speech. Only the distilled run also sees the frozen teacher's soft outputs and intermediate features from the training split. The extra projection is discarded at inference. Both use an exponential moving average and the same initialization, masking, gain perturbation, sample order and optimizer schedule. Each saved CPU detector occupies 5.52 MB and has no teacher dependency. The [small package described in the setup guide](DETECTION.md#environments-and-local-copies) was unpacked separately and run in all four settings. Direct WAV and piped PCM inputs gave identical distilled alerts on the example.

| Trainable network | Updates | Epochs | Best epoch | Development hits by 500 ms with 40 ms reserved | Fit time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct head | 3,164 | 14 | 10 | 688 / 764 | 3.0 min |
| Labels alone[^file-10] | 14,344 | 22 | 18 | 412 / 764 | 12.9 min |
| Distilled[^file-11] | 14,344 | 22 | 17 | 425 / 764 | 15.5 min |

### Small models on held-out speech

| Setting | Detected / 951 | By 500 ms / 938 | By 500 ms with 40 ms reserved | Clean alerts | False/h | Similar /h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Labels, primary | 376 | 373 | 372 | 73 | 7.05 | 16.53 |
| Distilled, primary | 367 | 362 | 361 | 62 | 5.99 | 12.27 |
| Labels, two per hour on development | 285 | 283 | 283 | 26 | 2.51 | 5.87 |
| Distilled, two per hour on development | 250 | 248 | 248 | 21 | 2.03 | 2.67 |
| Labels, strict | 223 | 222 | 222 | 10 | 0.97 | 2.67 |
| Distilled, strict | 164 | 163 | 163 | 8 | 0.77 | 0.00 |

**The first distillation did not preserve the larger model's advantage.** At the primary operating points it changed timely recall by −1.17 percentage points relative to labels alone (95% paired interval −2.66 to +1.35) and false alerts by −1.06/h (−3.09 to +0.58). Both differences are uncertain. This compares one seed and different observed false-alarm rates. At the same two-per-hour development budget used for Balanced, both small models trail Matchbox on the input clock and trigger more often. More CPU speed alone cannot recover that accuracy.

The research Mac keeps both curves in `artifacts/detection/small-labels/curve-test.json` and `artifacts/detection/small-distilled/curve-test.json`. The paired results with a 40 ms allowance are in `artifacts/detection/paired-reserve.json`.

## Compression and a shorter encoder

[Calibration](DETECTION_PROTOCOL.md#a-smaller-pretrained-encoder) and precision selection[^file-12] were fixed on development. A group of 64 weights shares quantization parameters. Dense transforms in the encoder, including two 1×1 convolutions per block, use the reduced bit depth. The remaining speech weights retain FP16 precision. The full-depth model retains its decoder. Timings here are single warm development streams. The 500 ms column charges a fixed 40 ms for computation on development.

| Speech weights | MB | Balanced by 500 ms / 764 | Ordinary false/h | P95 / 80 ms step | Speed | Late steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 1,276 | 586 | 1.97 | 12.37 ms¹ | 6.87×¹ | 0¹ |
| 8-bit | 710 | 590 | 1.97 | 15.95 ms | 7.67× | 2 |
| 4-bit | 408 | 594 | 1.72 | 10.34 ms | 8.84× | 0 |

¹ The original timing used Direct, which has the same encoder and computation as Balanced but a different cutoff. The reduced models used Balanced. The 4-bit Assisted detector, with a streaming spelling path, used 12.48 ms at P95, ran at 8.02× and had no step over 80 ms in this short trial. The timing runs include machine load. Smaller files do not guarantee faster execution on another device.

Both reduced versions qualified. Only the smaller passed to the held-out comparison. The table uses the 938 timed references, 951 total occurrences and 10.357 hours of ordinary controls. **500 + cost** adds the fixed 40 ms reserve. All other timing columns here are on the input clock.

| Detector | Detected | 500 ms | 500 + cost | 750 ms | 1 s | False/h | Similar alarms | Extra on positives |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4-bit Direct | 844 | 820 | 815 | 829 | 833 | 8.59 | 34 | 27 |
| 4-bit Strict | 614 | 604 | 594 | 607 | 608 | 0.77 | 3 | 4 |
| 4-bit Balanced | 703 | 689 | 678 | 693 | 694 | 1.54 | 10 | 6 |
| 4-bit Blend | 757 | 737 | 734 | 745 | 747 | 1.64 | 12 | 7 |
| 4-bit Blend + text | 880 | 737 | 734 | 786 | 852 | 1.74 | 12 | 49 |
| 4-bit Staged | 798 | 745 | 735 | 788 | 789 | 2.22 | 14 | 10 |
| 4-bit Staged + text | 886 | 745 | 735 | 815 | 862 | 2.32 | 14 | 18 |
| FP16 Staged + text | 899 | 744 | 739 | 820 | 870 | 2.22 | 12 | 23 |

The apparent one-word advantage for the reduced model reverses with a 40 ms reserve. The different counts also hide changes in which words were caught. Original compressed scores[^file-13] and Staged scores[^file-14] predate the incremental tests.

### Keeping 16 of 24 layers

Each shorter model uses a **373,298-parameter** classifier, trained over the same 30,768 clips for 14 epochs, 3,164 updates. The labels run[^file-15] took 186 s and selected epoch 7. The teacher-assisted run[^file-16] took 199 s and selected epoch 10. The saved 16-layer model omits eight encoder layers, the text decoder, the language prompt and the tokenizer.

| Version | Detected / 951 | By 500 ms / 938 | With 40 ms reserved | By 750 ms | Clean alarms | False/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 layers, labels | 794 | 686 | 677 | 781 | 32 | 3.09 |
| 16 layers, distilled | 781 | 710 | 704 | 770 | 25 | 2.41 |
| 16 layers, distilled and quantized | 778 | 718 | 709 | 766 | 25 | 2.41 |

The development decision[^file-17] favored the distilled head on the sum of its 500 and 750 ms counts. Its 500 ms advantage on test over the other 16-layer head was 2.56 percentage points (paired group interval 0.00 to 5.50), while eventual detections fell by 13. The shortened 4-bit version lost 26 timely words against FP16 Staged, a difference of −2.77 points (−5.01 to +0.32). These are exploratory comparisons.

The short model[^file-18] has 236,439,552 encoder weight bytes plus 1,501,384 classifier bytes. It ran at 10.16× on the Mac with a 9.07 ms P95, zero missed 80 ms periods in 1,305 updates and a 10.02 ms slowest step. In a separate 64-clip live check[^file-19] all 32 alerts agreed with batch class and input time. Only this development sample and the warm timing sequence were used for its single-stream speed and parity checks. Its row above comes from the full held-out batched comparison.

## What 500 ms means

[Timing, predictive context and first principles](LATENCY.md) explains why a detector can process audio faster than real time and still need several hundred milliseconds of speech. The available audio calculation[^file-20] uses fixed, matched alert times. For Staged + text with 40 ms reserved and ideal knowledge of the final word boundaries, the 500 ms queue still held all of 739 words, part of 101, and none of 98. It retained 83.3% of the target duration. This is a timing ceiling. The separate edit simulation includes a real window, whole playback blocks and an editing margin.

## Single-stream replay at 500 ms

**A real-time detector and a successful edit are separate checks.** The 4-bit Staged + text detector signaled **736 of 938** words in time (78.5%). With a simulated 500 ms playback delay the chosen edit covered **721** (76.9%) completely, **112** partly and **105** had no overlap with a correct edit. The warm M1 Max took 9.48 ms per 80 ms step at median. Only 297 alerts arrived by the end of the marked word. A live application would need editable audio already in memory to recover the beginning of most words.

### Podcast results with computation included

The incremental run[^file-21] replayed all 10,610 clips, 13.465 hours, one stream at a time. The detector shared a single 4-bit speech encoder between ten rules, including the decoder, and charged the whole step to every rule. The two small models ran separately on CPU. Each row counts all 938 timed targets at each deadline. **Any** counts correct classes anywhere in a clip out of 951. **Near** counts alerts on the 1,390 similar-sounding controls. **Extra** counts triggers beyond the reference class totals on positive clips.

| Detector | Any | By 250 ms | By 500 ms | By 1 s | Median ms | Clean alerts | False/h | Near | Extra |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4-bit spelling alone | 824 | 0 | 0 | 761 | 751 | 3 | 0.29 | 1 | 13 |
| 4-bit Strict | 615 | 4 | 595 | 609 | 351 | 7 | 0.68 | 3 | 2 |
| 4-bit Balanced | 704 | 7 | 680 | 695 | 350 | 16 | 1.54 | 10 | 6 |
| 4-bit Assisted | 876 | 7 | 680 | 840 | 351 | 17 | 1.64 | 10 | 36 |
| 4-bit Blend | 756 | 11 | 735 | 746 | 349 | 20 | 1.93 | 11 | 7 |
| 4-bit Blend + text | 882 | 11 | 735 | 853 | 350 | 21 | 2.03 | 11 | 49 |
| 4-bit Staged | 797 | 11 | 736 | 788 | 350 | 25 | 2.41 | 13 | 10 |
| 4-bit Staged + text | 888 | 11 | 736 | 862 | 350 | 26 | 2.51 | 13 | 18 |
| 4-bit Direct | 841 | 23 | 813 | 830 | 350 | 87 | 8.40 | 33 | 26 |
| 4-bit Joint | 901 | 20 | 805 | 878 | 350 | 84 | 8.11 | 28 | 66 |
| Small, labels | 376 | 7 | 372 | 373 | 340 | 73 | 7.05 | 31 | 13 |
| Small, distilled | 367 | 5 | 361 | 363 | 340 | 62 | 5.99 | 23 | 13 |

For **complete words at a 500 ms budget**, 4-bit Blend made one fewer timely detection and six fewer ordinary false alerts than Staged + text. For **late recoveries**, Staged + text added 116 hits by 1 s relative to Blend. It also produced 20 alerts with no valid one-to-one temporal match on timed positive clips. Increasing sensitivity to Direct added 77 timely hits at a cost of 61 additional ordinary false alerts. These are choices on the same test material. The selection of interesting comparisons is exploratory.

The 4-bit audit[^file-22] shows the limits of the aggregate. For Staged + text, per-word timely counts were 151/192, 279/317, 243/295, 18/45, 4/11 and 41/78 in [vocabulary order](../matchbox/vocabulary.py). Averaging equally over 34 positive groups gives 73.9%. Removing the largest group gives 77.0%. The speaker-group bootstrap[^file-23] gives a 95% interval of 72.7–83.4% for timely detection and 0.95–4.15 ordinary false alerts per hour. The 43 timely alerts that consumed end-of-clip padding depend on stream termination. Ignoring all of them would give 693/938. A continuous podcast would supply actual following speech, which could help or hurt.

Of the 710,968 updates, 21 took longer than their 80 ms period. P95 was 11.67 ms, P99 13.89 ms, and the worst step took 336 ms. The maximum step plus accumulated queue delay was 669 ms. Processing ran at 8.24× the 80 ms stream cadence. Counting the original 13.465 hours of speech against all 6,902 seconds of computation, including the end padding on every short clip, gives 7.02×. The 4-bit Staged + text output reproduced the compressed batched alert classes on 10,605 of 10,610 clips and the classes and input times on 10,583. Both small models reproduced all 10,610 batched alert sequences exactly. Their respective P95 step times were 0.65 ms for labels and 0.61 ms for distilled.

### How much speech the edit covered

The window fixed on development[^file-24] reaches 500 ms back and 240 ms forward from the required input tick. Actual backward reach is shorter after computation, queueing, rounding to a 20 ms output block and a further 20 ms scheduling margin. The edit simulation[^file-25] uses only compatible correct alerts to credit coverage. It counts every applied edit for collateral time. **Outside** is time edited outside annotated words on the timed positive clips, divided by all marked words. It can include pauses. **Clean s/h** measures how much audio was replaced per hour on ordinary controls.

| Detector | Full | Part | Miss | Marked duration covered | Clean s/h | Outside ms per target |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4-bit Strict | 590 | 19 | 329 | 63.0% | 0.45 | 216 |
| 4-bit Balanced | 669 | 26 | 243 | 72.9% | 1.03 | 250 |
| 4-bit Blend | 720 | 25 | 193 | 78.3% | 1.26 | 270 |
| 4-bit Staged | 721 | 67 | 150 | 81.4% | 1.59 | 290 |
| 4-bit Staged + text | 721 | 112 | 105 | 82.5% | 1.59 | 347 |
| 4-bit Direct | 788 | 41 | 109 | 87.3% | 5.47 | 312 |
| Small, labels | 363 | 10 | 565 | 40.7% | 4.64 | 140 |
| Small, distilled | 354 | 9 | 575 | 39.1% | 3.81 | 137 |

In Staged + text, 26 ordinary alerts created 25 distinct interruptions and replaced 16.50 seconds across the 10.36 clean hours. On positives, 325.24 seconds outside the reference marks would also be replaced. A missing syllable, an extra beep and intelligibility are listening questions. Mask overlap alone cannot answer them.

As a separate check I passed the recorded alerts and their actual queueing delays through the [20 ms audio renderer](../detection/check_playback.py) on all 881 timed positive clips. Across 70,339,998 original samples per setting, Blend edited 8,037,758 samples in 711 clips and Staged + text edited 9,412,159 in 824 clips. The rendered edit spans matched the arithmetic simulation and every sample outside those spans remained unchanged.

In the before/after check[^file-26], offline Parakeet identified 905 of the 938 reference occurrences in the original clips. After 4-bit Staged + text editing, it still identified **126 of those 905** (13.9%). With Blend it identified **171** (18.9%). Staged + text had two additional class predictions beyond the original counts, and Blend had none. This comparison counts the same target class within a clip, capped by reference counts. It cannot prove what people would hear.

Among single-target clips for Staged + text, the recognizer retained 2/627 source-recognized occurrences on fully covered words, 42/97 on partial edits and 75/78 on misses. Another 7/103 remained in multi-target clips. A beep can obscure other sounds, and an offline recognizer may supply a missing word from context. The [first-sound analysis](DETECTION_FIRST_SOUND.md#what-a-second-recognizer-could-still-pick-out) further restricts its examples to one matching beep.

### Where the deadline was lost

The deadline audit[^file-27] attributes the 202 Staged + text misses to 61 unmatched words, 130 requiring later input and 11 at the exact 500 ms tick. Reducing compute alone cannot rescue any of these at positive processing cost. Of the 112 partial edits, 97 started late and 15 ended early. The 105 misses comprised 61 without a compatible alert and 44 whose edit arrived too late to overlap.

Only **one** target received a signal strictly before 100 ms, and 11 by 250 ms. These are the **500 ms detector** on its original timing grid. At 250 ms the ideal edit opportunity[^file-28] would retain all of 11, part of 742, and none of 185, or 57.8% of target duration. The two earlier-window training runs remain at development. Neither earlier model has been evaluated on held-out data.

For recorded material the read-ahead simulation[^file-29] permits up to one second of already decoded lead. On a warm Mac, analyzing the first half second took 65.8 ms at median, 75.3 ms at P95, 86.6 ms at P99 and 173.4 ms at worst. It finished under 100 ms on 10,573 of 10,610 clips and within 250 ms on all. With playback starting immediately after that work, two later updates on one recording fell behind, by at most 147 ms. With a fixed 99 ms start, 39 recordings were late initially and 40 were affected overall. A 250 ms start still had the one later gap because the lead is bounded. A missed lead target need not overlap a word. These estimates exclude cold loading, downloads, decoding and routing. Live calls cannot supply future sound.

### Listen to one verified example

The [rendering and verification guide](DETECTION.md#check-a-500-ms-edit) gives the local paths for the synthetic original, 4-bit Staged and 4-bit Staged + text examples and the sample checks.

**All three files can contain explicit speech.** The 23.555-second example has five marked words. Both 4-bit settings detected all five. Three were fully covered. Two ended 10 and 40 ms after the corresponding edits, for 97.3% of marked duration covered. The acoustic-only version replaced 3.50 seconds, 1.68 seconds of it outside the marked words. The spelling check added a sixth alert during the sentence containing “beach” and replaced 4.20 seconds overall. Every sample outside the edits matched the original. The files omit the initial 500 ms wait for alignment.

On this same synthetic example, the shorter encoder[^file-30] signaled four targets. The small labels[^file-31] and distilled[^file-32] versions each signaled one. These are functional checks. The speech above was selected for a demonstration, so use the held-out counts to compare models.

## Did compression cost accuracy?

In the FP16 run[^file-33], the same recordings and ten policies used the original speech weights. Both sizes processed all 710,968 steps including end padding. The deadline starts at the marked word onset. The edit[^file-34] uses the same frozen window. Counts are out of 938. **False/h** uses the ordinary 10.357 clean hours.

| Setting | FP16 by 500 | 4-bit by 500 | FP16 full | 4-bit full | FP16 false/h | 4-bit false/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spelling | 1 | 0 | 1 | 0 | 0.19 | 0.29 |
| Strict | 600 | 595 | 597 | 590 | 0.87 | 0.68 |
| Balanced | 700 | 680 | 689 | 669 | 1.54 | 1.54 |
| Blend | 739 | 735 | 721 | 720 | 1.64 | 1.93 |
| Staged | 742 | 736 | 724 | 721 | 2.22 | 2.41 |
| Staged + text | 742 | 736 | 724 | 721 | 2.32 | 2.51 |
| Direct | 816 | 813 | 791 | 788 | 8.30 | 8.40 |

**Staged + text** reached 79.1% on time in FP16 and 78.5% in 4-bit. Of the same 938 occurrences, 710 were on time for both, 32 only for FP16, 26 only for 4-bit and 170 for neither. The paired group bootstrap[^file-35] puts the 4-bit change at −0.64 percentage points (95% interval −2.51 to +1.26) and +0.19 ordinary false alerts per hour (−0.61 to +1.17). The sample cannot establish equivalence or a reliable win.

FP16 eventually signaled 899 of 951 classes and matched 886 timed words. It caught 1 strictly under 100 ms, 12 by 250 ms and 870 by one second. It needed end-of-clip padding[^file-36] for 45 of the 742 timely alerts. The other 196[^file-37] comprised 52 unmatched words, 139 later inputs and 5 inputs exactly at the deadline. As in 4-bit, zero matches with input strictly before 500 ms were lost to compute or backlog. The 500 ms edit covered 724 words completely, 116 partly and 98 not at all. This covered 82.9% of target duration and removed 1.54 seconds per clean hour.

| Mac podcast replay | FP16 | 4-bit |
| --- | ---: | ---: |
| Speech weight file | 1,276 MB | 408 MB |
| Median compute per 80 ms update | 12.46 ms | 9.48 ms |
| P95 | 14.30 ms | 11.67 ms |
| Updates exceeding 80 ms | 43 | 21 |
| Source audio seconds per compute second, including padding costs | 5.36 | 7.02 |
| Median Staged + text alert from onset | 353 ms | 350 ms |
| Warm processing of first 500 ms, median / P95 | 86.4 / 95.0 ms | 65.8 / 75.3 ms |
| Clips ready in under 100 ms with audio already decoded | 10,320 | 10,573 |

The FP16 read-ahead schedule[^file-38] had one later slip of 11 ms on one clip after the initial prefill. Four clips needed more than 250 ms to start. The shorter warm step in 4-bit has a real throughput benefit. The 3 ms difference in median alert delay is small relative to the 80 ms decision grid.

## Transfer beyond the podcast sample

See [sources and sampling](MATCHBOX.md). The local 4-bit summaries for calls, interviews, read speech and narration are under `artifacts/detection/replay/int4/` in `calls/summary.json`, `interviews/summary.json`, `cv-adapt/summary.json` and `libri/summary.json`, respectively.

The same **4-bit Staged + text** settings ran without recalibration. The five sets span 14,754 recordings or segments and 27.28 hours. A call keeps its entire running state until hang-up. Other segments reset between clips. The 500 ms rule and measured queue are the same. **Matched** counts correct alerts through one second after the end of each marked word, including late alerts. A false alert on a clean file counts even if the edit would fall off the end.

| Sample | By 500 ms | Matched | Full / part / missed | Clean alerts | Clean hours | False/h | Clean s/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Podcast clips | 736 / 938 | 877 | 721 / 112 / 105 | 26 | 10.357 | 2.51 | 1.59 |
| Complete calls | 7 / 16 | 10 | 5 / 5 / 6 | 22 | 3.355 | 6.56 | 4.59 |
| DC interview segments | 122 / 172 | 143 | 121 / 18 / 33 | 19 | 2.196 | 8.65 | 6.06 |
| Common Voice read speech | 36 / 137 | 70 | 35 / 10 / 92 | 0 | 0.856 | 0.00 | 0.00 |
| LibriSpeech clean narration | — | — | — | 6 | 5.403 | 1.11 | 0.78 |

The calls contain just 16 marked words across 34 recordings. Ten are the same spelling. One recording contributes 109 of 172 interview targets. Read speech contains repeated prompts and only three represented sound classes. It provides less than an hour of clean audio. A zero count there gives limited assurance. Speaker independence and timing quality also vary by dataset. The [earlier study](MATCHBOX_RESULTS.md#how-much-to-trust-these-numbers) describes those limitations.

The word mix explains part of the drop. On read speech the model caught only 13 of 86 occurrences of “damn”, 20 of 29 of the shorter F-word and 3 of 22 of the other class. Applying the six podcast rates to the word counts in each set would give 76.8 timely words on read speech, 133.9 on interviews and 10.3 on calls. The actual counts were lower on all three sets. This is a descriptive comparison. Differences in speaking style, noise, labels and alignment are entangled.

### Does a later decision fix the misses?

An independent offline check[^file-39] pairs the same reference words with Parakeet. It uses whole short excerpts or 20-second intervals with up to two seconds of surrounding context. It requires the predicted midpoint to be within 500 ms of the reference midpoint. That tolerance has no playback meaning. Relaxing it to a second did not change the counts below.

| Sample | Offline localized | Both offline and timely | Timely only | Offline only | Neither | Offline clean alerts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Calls[^file-40] | 14 / 16 | 7 | 0 | 7 | 2 | 2 |
| Interviews[^file-41] | 154 / 172 | 119 | 3 | 35 | 15 | 4 |
| Read speech[^file-42] | 113 / 137 | 34 | 2 | 79 | 22 | 0 |
| Narration[^file-43] | — | — | — | — | — | 0 |

On read speech 34 correct streaming matches came after 500 ms and 67 never matched. On interviews those counts were 21 and 29. On calls they were 3 and 6. Waiting longer for the same alert stream only helps the first of those two groups. The offline reference uses a different recognizer and can use future audio, so its advantage cannot be attributed entirely to additional context.

### Do the original weights close the gap?

The FP16 comparison[^file-44] used the same recordings, threshold settings and 500 ms deadline. The rows below show the original weights with Staged + text. The last two columns split the missed deadline into words matched later and words without any compatible match. The latter includes a wrong class or a time outside the matching window.

| FP16 sample | By 500 ms | Full / part / missed | Clean alerts | False/h | Late | No match |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Calls[^file-45] | 8 / 16 | 6 / 6 / 4 | 23 | 6.86 | 4 | 4 |
| Interviews[^file-46] | 121 / 172 | 121 / 22 / 29 | 19 | 8.65 | 27 | 24 |
| Read speech[^file-47] | 39 / 137 | 38 / 16 / 83 | 1 | 1.17 | 46 | 52 |

On 5.403 hours of clean narration[^file-48], FP16 generated 7 alerts (1.30/h) versus 6 (1.11/h) for 4-bit. The two models would replace 0.91 and 0.78 seconds per hour respectively. Neither detector had a chance to earn hits on this all-clean set.

Compared with 4-bit, FP16 caught one more call target, one fewer interview target and three more read targets by 500 ms. Its larger advantage on read speech came later. It matched 85 words eventually versus 70 for 4-bit. The independent recognizer located 113. Of the 98 FP16 deadline misses, 77 were found offline. Restoring the original weights alone did little for early recognition on these samples.

The totals conceal individual changes. Pairing each reference occurrence across the two replays, both versions signaled 31 read words in time, eight were timely only in FP16 and five only in 4-bit. Of the eight, five had a late 4-bit alert and three had no 4-bit match. The corresponding counts for interviews were 119 in both, two in FP16 alone and three in 4-bit alone. Seven call targets were timely in both and one in FP16 alone.

The 250 ms counts were the same at both precisions across these three sources, with one timely target on calls, three on interviews and two on read speech. None of these Staged + text alerts arrived strictly before 100 ms. Only the fixed 500 ms models were replayed here.

### Throughput and stream starts

The 4-bit model needed **13,358 seconds** of computation for 27.28 hours of source audio, or **7.35×** the original duration per second. Of 1,374,088 steps, 67 took over 80 ms. On every source the P95 was below 12 ms. This includes all ten settings running together. The recorded times are warm inference on a Mac and exclude file I/O, decoding and routing. They do not establish power or latency on a phone.

FP16 required **17,603 seconds** for the same 27.28 hours, or **5.58×** source speed. Of its 1,374,088 steps, 187 took over 80 ms. The highest P95 across its five sets was 14.71 ms. Together the two large versions processed **2,748,176 updates**. Reconstructing the queue from the measured duration of every update reproduced the alert counts for both versions and the two smaller networks on all five sets.

The call-file startup check[^file-49] is an important exception to the fast podcast starts. The first step after reset took 214 ms at median and exceeded 80 ms on 19 of 34 calls. Processing the first 500 ms of those already decoded recordings took 269 ms at median and 541 ms at P95. Only four finished under 100 ms and 16 within 250 ms. The short clips were processed in rapid succession. This study does not identify the cause of the startup difference or measure an actual player opening a file.

FP16 on the same calls[^file-50] had a median 715 ms first step, compared with a median 12.65 ms for all steps. The warm prefill needed 798 ms at median and 1,100 ms at P95. No call finished the initial analysis under 100 ms and 14 finished within 250 ms. After starting playback with 500 ms analyzed, 21 further updates on two calls fell behind the required lead. For 4-bit there were no later shortfalls in that simulation. A player would have to manage these startup and reset costs even when the source samples are immediately available.

[^file-1]: Research Mac · `artifacts/detection/sample.json`
[^file-2]: Research Mac · `artifacts/detection/parakeet-test.json`
[^file-3]: Research Mac · `artifacts/detection/paired.json`
[^file-4]: Research Mac · `artifacts/detection/live-80.json`
[^file-5]: Research Mac · `artifacts/detection/live-320.json`
[^file-6]: Research Mac · `artifacts/detection/live-head-reference.json`
[^file-7]: Research Mac · `artifacts/detection/live-head.json`
[^file-8]: Research Mac · `artifacts/detection/live-combo.json`
[^file-9]: Research Mac · `artifacts/detection/early-head/selection.json`
[^file-10]: Research Mac · `artifacts/detection/small-labels/selection.json`
[^file-11]: Research Mac · `artifacts/detection/small-distilled/selection.json`
[^file-12]: Research Mac · `artifacts/detection/compression-choice.json`
[^file-13]: Research Mac · `artifacts/detection/compressed-4-test/summary.json`
[^file-14]: Research Mac · `artifacts/detection/compressed-4-test/staged-summary.json`
[^file-15]: Research Mac · `artifacts/detection/branch-labels/selection.json`
[^file-16]: Research Mac · `artifacts/detection/branch-teacher/selection.json`
[^file-17]: Research Mac · `models/detection/branch-selection.json`
[^file-18]: Research Mac · `artifacts/detection/live-compact.json`
[^file-19]: Research Mac · `artifacts/detection/replay/compact/check/summary.json`
[^file-20]: Research Mac · `artifacts/detection/budgets-test.json`
[^file-21]: Research Mac · `artifacts/detection/replay/int4/podcasts/summary.json`
[^file-22]: Research Mac · `artifacts/detection/replay/int4/podcasts/audit.json`
[^file-23]: Research Mac · `artifacts/detection/live-paired-student-labels-int4.json`
[^file-24]: Research Mac · `artifacts/detection/mask500-dev.json`
[^file-25]: Research Mac · `artifacts/detection/replay/int4/podcasts/mask500.json`
[^file-26]: Research Mac · `artifacts/detection/playback-check.json`
[^file-27]: Research Mac · `artifacts/detection/replay/int4/podcasts/deadline-audit.json`
[^file-28]: Research Mac · `artifacts/detection/replay/int4/podcasts/budgets.json`
[^file-29]: Research Mac · `artifacts/detection/replay/int4/podcasts/read-ahead.json`
[^file-30]: Research Mac · `artifacts/detection/demo-compact.jsonl`
[^file-31]: Research Mac · `artifacts/detection/demo-labels.jsonl`
[^file-32]: Research Mac · `artifacts/detection/demo-student.jsonl`
[^file-33]: Research Mac · `artifacts/detection/replay/teacher/podcasts/summary.json`
[^file-34]: Research Mac · `artifacts/detection/replay/teacher/podcasts/mask500.json`
[^file-35]: Research Mac · `artifacts/detection/live-paired-student-labels-teacher-int4.json`
[^file-36]: Research Mac · `artifacts/detection/replay/teacher/podcasts/audit.json`
[^file-37]: Research Mac · `artifacts/detection/replay/teacher/podcasts/deadline-audit.json`
[^file-38]: Research Mac · `artifacts/detection/replay/teacher/podcasts/read-ahead.json`
[^file-39]: Research Mac · `artifacts/detection/transfer-int4.json`
[^file-40]: Research Mac · `artifacts/detection/replay/offline/calls/summary.json`
[^file-41]: Research Mac · `artifacts/detection/replay/offline/interviews/summary.json`
[^file-42]: Research Mac · `artifacts/detection/replay/offline/cv-adapt/summary.json`
[^file-43]: Research Mac · `artifacts/detection/replay/offline/libri/summary.json`
[^file-44]: Research Mac · `artifacts/detection/transfer-teacher.json`
[^file-45]: Research Mac · `artifacts/detection/replay/teacher/calls/summary.json`
[^file-46]: Research Mac · `artifacts/detection/replay/teacher/interviews/summary.json`
[^file-47]: Research Mac · `artifacts/detection/replay/teacher/cv-adapt/summary.json`
[^file-48]: Research Mac · `artifacts/detection/replay/teacher/libri/summary.json`
[^file-49]: Research Mac · `artifacts/detection/replay/int4/calls/read-ahead.json`
[^file-50]: Research Mac · `artifacts/detection/replay/teacher/calls/read-ahead.json`
