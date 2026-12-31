# E13 · How small can Nemotron go?

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

29 December 2026 · [Interactive comparison](LOCAL_DEMOS.md#dashboard) · [Hear the edits](LOCAL_DEMOS.md#depth-comparison) · [All tables](DEPTH_TABLES.md) · [Protocol](DEPTH_PROTOCOL.md) · [Replay](DEPTH_REPLAY.md)

**Keep the current phone models.** We got six layers down to **98.4 MB**. We could not keep the earlier coverage. None of the 90 comparisons with 4-bit weights or the 72 checks with FP16 weights reached even 95% of the earlier leader’s count while meeting both false-alert limits. With half a second of preview, the smallest file caught **531 of 938** on time. Original caught **741**. The student left **400** words completely audible against **101** for Original.

![Twelve comparisons. Only eight and six layers at 500 ms stayed inside both alert limits.](depth-comparison.svg)

Every bar uses the same 938 words and allows the first sound through. Bar length is relative to the earlier leader in that column. The ticks mark 156, 602 and 741. Green means both alert limits held. The [complete table](DEPTH_TABLES.md#primary-4-bit-results) includes the whole-word results, paired differences and uncertainty.

## Which choices held both limits?

The primary column uses each depth’s standard setting selected on development speech. The final column includes both predeclared quieter settings. These highest counts are descriptive. Confirm any choice on new shows before switching models.

| Preview | Earlier best and limits | Most caught within limits, primary | Most caught within limits, quieter |
| --- | --- | --- | --- |
| 100 ms | Tuned 20 ms · 156 · 24 / 4 | None | 6 layers · 31 · 8 / 4 |
| 250 ms | Tuned 20 ms · 602 · 21 / 5 | None | 16 layers · 473 · 21 / 5 |
| 500 ms | Original · 741 · 26 / 13 | 8 layers · 555 · 21 / 7 | 12 layers · 587 · 24 / 4 |

Counts after the catches are ordinary / soundalike alerts. At 100 ms the quieter result uses the most restrictive rule with the later six-layer checkpoint. A discarded 12-layer checkpoint caught 67 with 21 / 4, but its selection would require looking at the test results. At 250 and 500 ms it uses the stricter rule with pass eight. For example, 12 layers caught 562 at 250 ms with 31 / 8 alerts. That missed both limits. The stricter version caught 527 with 27 / 4, still six ordinary alerts over the limit. Even the best raw primary count for each delay trailed its reference by 32, 40 and 107. The paired 95% speaker-group intervals for these three differences all fall below zero on this benchmark.

**One small file across delays.** The six-layer pass-eight file with the stricter setting caught 18 / 423 / 460 at 100 / 250 / 500 ms within both limits at each delay. More preview helped it substantially. At 500 ms the primary rule also held the limits and caught 71 more words overall. We tested the smaller classifier file with the same cutoffs. Its primary results matched the 102.4 MB export on every word and both alert counts. Comparing the actual edit lists found 0 / 1 / 5 clips with changed boundaries across the three delays.

**The smaller alternative we already had.** In earlier trials at 500 ms the 24.3 MB [Earlybird with a second classifier](PHONE_VALIDATION.md#playback-tradeoffs-on-those-same-words) caught 663 with alerts of 26 / 12. The 26.3 MB [E02 version](EARLYBIRD_DISTILL.md) caught 648 with 19 / 8. Both fit the limits and beat even the 634 raw catches of the highest-scoring primary 4-bit Nemotron student. The historical comparison uses the processing costs of each system with the same 10 ms edit precision. These are research candidates.

## How much did compression cost?

The [precision check](DEPTH_PRECISION.md) repeated the tests with the same eight checkpoints before converting dense weights to 4-bit. The results below use independently selected settings. The earlier 100 and 250 ms reference file is 1,178.8 MB and the 500 ms reference is 398.7 MB. The 12-layer FP16 detector at 500 ms already outweighs Original.

| Preview | Best FP16 within both alert limits across the chosen settings | MB | Ordinary / similar | Earlier leader |
| --- | --- | ---: | ---: | ---: |
| 100 ms | 16 layers, stricter · 88 | 823.2 | 21 / 3 | 156 |
| 250 ms | 8 layers, stricter · 466 | 420.2 | 16 / 3 | 602 |
| 500 ms | 12 layers, stricter · 598 | 621.7 | 20 / 4 | 741 |

The six-layer FP16 file at **319.4 MB** was the only FP16 size smaller than Original. At 500 ms it caught 549 with 24 / 8 alerts. Compared with 4-bit at the same depth, that is 18 more catches at over three times the file size. At 250 ms the 12-layer FP16 model caught 586 with 47 / 15 alerts. The reference had 21 / 5. The eight-layer model gained 28 catches over its 4-bit version at this delay but still exceeded the soundalike limit by two.

**Holding the decision rule fixed** gives a different answer. On the twelve 4-bit primary rows we changed only the encoder precision. Net changes ranged from two fewer to sixteen more timely catches. On six layers at 500 ms, 180 clips had different alert sequences, but the net catch count stayed at 531. Recalibration explains the difference between that count and the 549 above. Restoring precision alone did little to recover the lost words.

No FP16 setting passed the 95% milestone. As a more restrictive diagnostic, count extra alerts on target clips too. All the selected 4-bit settings that passed the two main limits also passed this third check. The 88 and 466 FP16 rows above both failed the third check. These FP16 controls did not undergo the additional speech or speed validation.

[All precision results](DEPTH_TABLES.md#separating-weight-precision-from-depth) · [4-bit CSV](../artifacts/detection/depth/w4/comparison.csv) · [FP16 CSV](../artifacts/detection/depth/w16/comparison.csv)

## Did the alert advantage repeat?

For the primary 500 ms setting, **8 and 6 layers held both limits on both sets**. The other primary settings had already failed the main benchmark. At 500 ms the 98.4 MB pass-eight file matched all seven counts below for the 102.4 MB six-layer detector. Among the quieter variants, the 12-layer 500 ms, 16-layer 250 ms and six-layer 100 ms choices also held both sets of alert limits. The six-layer stricter rule illustrates why one test can be misleading. At 100 and 250 ms it passed the original controls, then triggered four soundalike alerts against Tuned’s three on the separate controls at each delay.

These are **additional** recordings with podcast edits prepared ahead of time. Each number in the four target columns counts an on-time mute with the first phoneme allowed. The last column counts unmatched alerts across the uninterrupted conversations. Duplicates, silence and missing labels can contribute, so that number is an interruption estimate.

| 500 ms | Known podcasts / 22 | Other podcasts / 77 | Interviews / 41 | Conversation / 22 | Ordinary / similar | Conversation extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 20 | 64 | 30 | 11 | 11 / 11 | 56 |
| 16 layers | 19 | 57 | 23 | 11 | 10 / 4 | 33 |
| 12 layers | 15 | 54 | 24 | 11 | 13 / 3 | 49 |
| 8 layers | 16 | 50 | 15 | 10 | 10 / 2 | 29 |
| 6 layers | 13 | 51 | 17 | 9 | 9 / 5 | 29 |
| 12 layers, stricter | 15 | 54 | 21 | 10 | 8 / 2 | 43 |
| 16 layers, stricter | 19 | 49 | 22 | 11 | 5 / 1 | 22 |

The new control sets contain 5.95 hours of ordinary speech and 1.08 hours of soundalikes. Sixteen uninterrupted conversations add 8.92 hours, with only four speaker combinations. The 77-word set lacks reliable speaker separation. The [full checks](DEPTH_TABLES.md#checks-on-additional-speech) include alignment changes, alternate starting offsets, playback timing and paired intervals. These samples can rule out a claim that a model held every limit. They are too small to certify a long-run error rate.

**Can one 98.4 MB file stay inside both pairs of limits?** Yes, if we accept a steep drop in coverage. Pass twelve with the most restrictive rules caught **31 / 236 / 379** while holding both alert limits on both sets at all three delays. Only its 100 ms setting was the preselected winner for that depth and alert budget. It left 803, 616 and 553 words entirely audible. The [same-file check](DEPTH_TABLES.md#one-file-and-one-alert-setting-on-both-sets) is exploratory. The pass-eight 531 result at 500 ms uses a different file and a different rule.

### Does streaming agree with the recorded benchmark?

The 91 short podcast clips contain 99 marked words. Across 12 primary comparisons, switching from batch scoring to 20 ms streaming changed five alert sequences and **one of 1,188 word outcomes**. At 500 ms the six-layer detector went from 64 to 65 timely mutes. At 6.76 seconds into that clip the batch score was 5.89380 and the streaming score was 5.89604. The cutoff was 5.89384. Both runs chose the same class. A [replay of that decision](DEPTH_TABLES.md#what-changed-at-the-decision-boundary) reproduced both outcomes. This is one reason to check the actual device implementation even when the weights are unchanged.

## Why did the students miss?

**100 ms is often a timing problem.** The 16-layer model caught 46 new words but lost 78 that Tuned caught. Of those 78 losses, 56 came too late. With precomputed podcast edits the count increases from 124 to 152. Tuned also increases, from 156 to 173. The extra false alerts remain.

**250 ms needs better evidence.** Twelve layers came closest to the reference. They gained 77 words and lost 117. Of those losses, 93 never crossed the chosen cutoff and 23 were late. The gap remained at 39 catches with both systems preparing edits ahead of playback.

**500 ms is mostly a recognition problem.** Twelve layers caught 52 words Original missed but lost 159. Of those losses, 154 never crossed the cutoff and two were late. It had just 639 correct-class matches in all. Even perfectly placed edits on those alerts would fall 102 words short of Original. Six layers had 535 matches, only four above its timely count. The smaller detector left 87.7 seconds audible past the opening sound compared with Original’s 34.0 seconds.

The S-word accounted for **62 of the 107 net losses** for twelve layers at 500 ms, and **115 of 210** for six. The 16-layer model triggered 23 ordinary alerts on the F class versus nine for Original. On the S class those counts were eight and sixteen. This suggests checking class-specific cutoffs on separate development speech. A lower cutoff across the board would risk more interruptions.

[Error breakdown by word and by decision](DEPTH_TABLES.md#words-the-earlier-leader-caught) · [Timing comparison](DEPTH_TABLES.md#processing-time-sensitivity)

## How much did the smaller models save?

Removing layers left the width at 1,024. Six layers still have **157.7 million parameters** including the classifier and frozen front end. Even if every parameter took exactly four bits and there were no file overhead, that dense network would occupy **78.8 MB**. The [earlier 20–40 MB goal](EARLYBIRD_DISTILL_PROTOCOL.md) calls for a narrower network or another way to remove weights.

| Detector | File, MB | Mac speed | Mean per 20 ms of audio | 95th percentile |
| --- | ---: | ---: | ---: | ---: |
| Tuned 20 ms | 1,178.8 | 2.76× | 7.24 ms | 13.45 ms |
| 16 layers | 244.4 | 4.30× | 4.65 ms | 9.17 ms |
| 12 layers | 187.6 | 4.98× | 4.02 ms | 7.69 ms |
| 8 layers | 130.8 | 5.42× | 3.69 ms | 6.56 ms |
| 6 layers | 102.4 | 5.76× | 3.47 ms | 6.27 ms |
| 6 layers, smaller classifier file | 98.4 | 5.72× | 3.49 ms | 6.23 ms |

All students here use pass eight. The [separate pass-twelve speed](DEPTH_TABLES.md#warm-streaming-speed-on-this-mac) for the eight-layer pick at 100 ms was 5.37×. Each measurement used 2,700 successive 20 ms chunks in one warmed stream, including the audio front end, encoder, classifier and three alert checks. Results describe active processing time for one short run. Tiny speed differences could be noise. The smallest file processed about twice as much audio per second as full Tuned. The earlier 500 ms leader, Original, has a different runtime and a **398.7 MB** phone file. Shrinking that file to 98.4 MB saves 75.3% in storage.

**Try the same example.** On the [private player](LOCAL_DEMOS.md#depth-comparison) or the [offline player described in the replay guide](DEPTH_REPLAY.md#hear-the-differences), leave 500 ms and Primary selected. Loop [excerpt 4](LOCAL_DEMOS.md#depth-comparison) and switch from Original to 12 layers. Original covers the target and the 12-layer detector misses it. [Excerpt 5](LOCAL_DEMOS.md#depth-comparison) is a clean soundalike. Original removes 710 ms while the 12-layer detector leaves it intact. The sample contains explicit speech. It uses the uniform 8 ms clock, and its eight targets illustrate the edits only.

### Did that speed advantage hold on the longer playlist?

Yes, against full Tuned in the same MLX code. The [91-clip measurement](DEPTH_TABLES.md#processing-time-sensitivity) includes processing the silence at the end of each clip. The 98.4 MB file ran at **4.15×** playback speed against **2.21×** for Tuned, a 1.87× throughput gain. At 16, 12, 8 and 6 layers, pass eight with the standard classifier ran at 3.32×, 3.64×, 4.09× and 4.25×.

On the same Mac playlist the earlier Swift players ran at 7.06× for Original and 4.81× for Tuned. The previous Earlybird implementation reached 16.70× using 80 ms packets and one gate. Engine, scheduling, padding, concurrency and system load differed. The smaller files have **no demonstrated speed advantage over the current Original player**. None of these measurements establishes iPhone performance.

Throughput averages can hide stalls. The 98.4 MB file finished 95% of 20 ms updates in 7.34 ms or less. Of 25,216 updates, 39 took longer than 20 ms and peak delay with a simulated queue was 179 ms. The largest individual backlog across all models was 415 ms for 12 layers. In a [post hoc check](DEPTH_TABLES.md#did-the-observed-queue-change-any-mutes) on the same 99 words, charging every update its measured cost instead of 8 ms lost one 16-layer catch at 100 ms. All other timely outcomes held. The 938-word comparison keeps the historical clock.

## What I would do next

- **For podcasts**, keep Original at 500 ms for coverage, with Tuned as the quieter option. Keep Tuned at 250 ms for shorter preview. I would not promise reliable filtering at 100 ms. The earlier leader catches only one in six on this test.
- **For a small file**, use the existing 24.3 MB and 26.3 MB Earlybird detectors as the next baselines. Try [E12](RESEARCH_IDEAS.md#experiment-priorities) using separate class cutoffs, then confirm on new, manually reviewed shows. The class breakdown suggests a useful test. It does not establish that cutoffs can close a 41-word gap to the milestone.
- **For a smaller Nemotron**, I would compare 12 layers at width 384 (about **36.9 MB**) against six at width 512 (**34.6 MB**) and supervise intermediate features using the later teacher layers. Six at width 384 would be about **24.8 MB**, comparable in size to Earlybird. These are [file-size estimates](DEPTH_TABLES.md#estimated-sizes-for-a-narrower-model). We have no accuracy or speed measurements at these widths. These students all used the beginning of the pretrained network. They also varied the number of fast layers with depth. This experiment rules out replacing the current models with these files. Other architectures and training schedules remain open.

## What we trained

Each model starts with the first 16, 12, 8 or 6 speech layers of NVIDIA’s pretrained Nemotron encoder. A fixed audio front end converts the waveform to features. The first 6, 4, 3 or 2 retained layers, respectively, process four staggered histories. The rest run every 80 ms. Each model has one classifier that makes a decision every 20 ms. All retained speech layers and the classifier learned together for seven passes after five passes of classifier warm-up. We checked gradients and verified changes in every retained layer. The front end stayed frozen so we could reuse the aligned training features.

The students learned from 30,768 clips, 8,268 timed targets and two teachers. Tuned supplied scores for 15 prediction tasks every 20 ms. Original provided scores for three acoustic tasks every fourth step. Each task covers the five target classes. Each teacher saw only the audio available by that step. Each student runs by itself without a teacher, transcript or speech decoder. The training objective combined the ordinary label loss with half the average teacher divergence. There was one seed per size and no same-depth control trained on labels alone. This measures how these trained students perform. It cannot isolate how much distillation alone contributed.

**What “Original” means here.** We kept the pretrained speech network and added our own direct sound check, a second acoustic check that can confirm a weak opening, and a transcript fallback. The 500 ms comparison includes that fallback. [The route audit](../podcasts/Tuned.md#which-check-triggered-each-timely-edit) traced all 741 timely results to sound on this benchmark. The text path can still affect partial mutes and other recordings. Tuned 20 ms uses 24 fine-tuned speech layers and an acoustic classifier.

**How settings were selected.** Two snapshots per depth, 540 settings per snapshot and 9,196 separate development clips. Ranking accounts for complete coverage, audible speech left over, fully untouched words and unnecessary edits. The 4-bit selection favored 16 layers at 100 and 500 ms and 12 at 250 ms. The single-file pick was 16 layers from pass eight. The earlier snapshot won despite a higher training loss. The two quieter alternatives used tighter limits at selection time. All decisions were locked before test inference.

**How timing was scored.** Every row used the same 10,610 clips and 938 timed words. A timely mute requires a class match, starts no later than the end of the first sound and lasts through the end of the word. Eight missing first-sound alignments required full coverage. The primary calculation preserves the earlier processing schedule, 20 ms playback reserve and a 10 ms edit grid. [Timing sensitivity](DEPTH_TABLES.md#processing-time-sensitivity) separates that comparison from uniform compute charges, pre-scanned podcasts and measured Mac speed. Lookahead is how far the player can edit ahead of playback. Cadence is the interval between checks.

**What “without increasing false positives” means.** Count triggers before merging adjacent mutes. Ordinary speech and deliberately similar-sounding words have separate ceilings on the same 10.36 and 1.88 control hours. We also track unmatched alerts on target clips, overlap outside marked words, and additional speech. Observing no increase on these samples does not guarantee a population rate. Word timing is automatic, and these 34 target speaker groups have been used repeatedly for model comparisons.

## Compute and reproducibility

The single A100 run took 45 minutes 22 seconds for 26,448 batches across 48 passes. Modal recorded **$2.18 of compute** in the local receipt `artifacts/detection/depth/billing.json`, including CPU and memory. The private volume contained training-only numerical data and public starting weights. Raw recordings and the evaluation data stayed local. The 340 files were verified locally before deleting the temporary volume. The temporary CLI profile was removed.

The [replay guide](DEPTH_REPLAY.md) covers saved model files, hashes, full score tables and offline commands. The phone app was left unchanged. File sizes are decimal MB for the detector weights. They exclude code and working memory, and the compact classifier expands to FP32 in memory. Speed measurements use the Mac.
