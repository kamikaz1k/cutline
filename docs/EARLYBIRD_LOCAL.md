# Earlybird catches words earlier. Nemotron catches more of them.

**28 December 2026** · [Phone listening test](LOCAL_DEMOS.md#earlybird) · [Dashboard](LOCAL_DEMOS.md#dashboard) · [All tables](EARLYBIRD_LOCAL_TABLES.md) · [Reproduce the study](EARLYBIRD_LOCAL_REPLAY.md)

**Keep Earlybird for 250 ms experiments. Keep Nemotron as the safety comparison at 500 ms and for prerecorded playback.** The smaller model exceeded Nemotron's 250 ms coverage on real podcasts and processed audio 3.46 times as fast on the Mac. It also left 118 more words completely audible at 250 ms. A late partial mute fails the timing test but can still leave less recognizable speech than a complete miss. Which is preferable needs listening tests. A general replacement would have to reduce those misses.

## Results on the same 938 marked words

The primary comparison uses one frozen rule per model for all playback delays. Every pass requires a correct-class alert and uninterrupted coverage through the word's end. The first-sound allowance includes complete mutes. The final column is a separate simulation using one Earlybird rule per delay and a conditional extension.

| Playback delay | Earlybird strict | Nemotron strict | Earlybird, first sound allowed | Nemotron, first sound allowed | Earlybird adaptive, first sound allowed |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 0 | 1 | 5 (0.5%) | 7 (0.7%) | 94 (10.0%) |
| 250 ms | 83 | 10 | **532 (56.7%)** | 387 (41.3%) | **551 (58.7%)** |
| 500 ms | 598 | 721 | 610 (65.0%) | **739 (78.8%)** | 658 (70.1%) |

At 250 ms the two systems both passed 305 words. Earlybird alone passed 227 and Nemotron alone passed 82. The net difference was **+15.46 percentage points**. The gap was +11.57 to +19.56 points in a 95% paired bootstrap interval over 107 target-bearing recordings. Using 34 larger linked groups gave +10.57 to +20.82. The three largest groups contribute 573 words. Removing all three still gives 232 vs 170 passes on 365 words, with 102 vs 61 words completely audible.

The two F-word spellings account for 103 of the 145 extra passes at 250 ms. On the other 429 words the result was 217 vs 175. Most Earlybird successes depend on allowing an opening sound. Moving the estimated transition 40 ms earlier changes the overall counts to 403 vs 155. Moving it 40 ms later gives 568 vs 560. In the 263 cases where two alignment methods agreed closely, changing alignment gave 172 vs 110 and 169 vs 112.

### What comes through the speaker

The table below combines all cuts that would actually affect playback. Accidental overlaps can mute a word without a correct alert. The four count columns are mutually exclusive. An opening-only case can include part of the first sound. Partial means at least some later speech leaks.

| At 250 ms | Fully muted | Opening only | Partial | Completely audible | Total exposed | Past first sound |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlybird | 84 | 450 | 105 | **299** | 148.16 s | 75.65 s |
| Earlybird adaptive | 90 | 463 | 86 | **299** | 146.50 s | 74.00 s |
| Nemotron | 13 | 375 | 369 | **181** | 154.76 s | 63.23 s |

Earlybird removed more beginnings and left more uninterrupted words. Counting only the sound after the permitted first phoneme, it leaked 12.42 seconds more than Nemotron. The 95% interval for the difference in completely audible words was +7.76 to +16.36 percentage points when resampling linked groups. The two results together explain why the coverage percentage alone can mislead.

The common Earlybird rule generated **34 ordinary false alerts over 10.36 hours (3.28/h)** versus 26 (2.51/h) for Nemotron. On 1.88 hours of similar-sounding controls the counts were 16 vs 13. At 250 ms, 15.00 vs 10.58 seconds of ordinary speech were muted. The corresponding times *outside the annotated words on positive clips* were 121.70 vs 208.38 seconds. The estimate of the ordinary alert-rate difference was imprecise, with a linked-group interval of −0.42 to +1.98 per hour.

### Which settings to try

- **250 ms** · Use `--profile delay250_f20 --extend` in the [Mac detector](../artifacts/detection/earlybird-pilot/cutline-earlybird.zip). It retains the main trigger rule. The active-word signal recovered 19 endings and cost 0.24 extra seconds on ordinary controls plus 9.62 seconds outside targets on positive clips. A fixed 400 ms hold recovered 21 endings but cost 4.28 and 87.30 extra seconds, respectively.
- **If false alerts dominate** · The preselected `guarded` profile with extensions passed 479 words at 250 ms with 25 ordinary and 11 similar-sounding errors. That is better coverage at slightly fewer observed errors than Nemotron, but it left 397 words completely audible. It is a poor default for a censor.
- **500 ms** · Even a perfect mute length and zero processing time cannot bring the main Earlybird gate to 739 passes. It produced only 656 matching alerts versus 877 for Nemotron. Of 328 failures, 282 lacked a matching alert, 22 were late, and 24 ended early. A looser optional setting (`delay500_f48` with extensions) reached 734 passes at the cost of 5.31 ordinary alerts per hour and 195 completely audible words. Nemotron left 101 completely audible at 500 ms.
- **100 ms** · The delay-specific setting changes both the gate and mute duration. Its 94 passes came with 26 ordinary errors, nine similar errors and 500 completely audible targets. At the last update that could still protect the second sound, the median available speech after the estimated first transition was 30 ms. For 209 of 930 aligned words there was none. At 250 ms the median was 170 ms. These amounts of evidence depend on this 80 ms clock and the guard.

## How much earlier and how much faster?

| Mac measurement | Earlybird | Nemotron |
| --- | ---: | ---: |
| Stored model weights | 21.66 MB | 407.90 MB for the 4-bit encoder alone |
| Median time per 80 ms input update | 2.37 ms | 9.48 ms |
| 99th percentile per update | 6.58 ms | 13.89 ms |
| Updates taking longer than 80 ms, out of 710,968 | 41 | 21 |
| Audio seconds per second of detector work | 24.29 | 7.02 |
| Median onset to alert, matched words only | 263 ms | 350 ms |
| Median time to scan 500 ms already in memory | 17.28 ms | 65.81 ms |

On the **653 words both matched**, Earlybird alerted earlier 597 times. The median paired saving was 80 ms of input and 86 ms including processing and queue time. Assigning both systems the same 8 ms per update still gave 532 vs 433 passes at 250 ms. The archived Nemotron implementation shared its encoder among several rules. It paid the full recorded step cost. These are implementation timings from different runs. The speed ratio is not a prediction for a dedicated phone implementation.

Replaying the fixed alerts in 25 ms steps, Earlybird covered 319 at 200 ms and **477 at 225 ms**, already above Nemotron's 387 at 250 ms. At 300 ms Nemotron had pulled ahead, 588 vs 569. The tradeoff changes with the buffer. Interpolation below one audio block would overstate the precision of this study.

One small optimization preserved the exact output on a separate [timing check](../artifacts/detection/earlybird-pilot/run-05/speed.json) using three training clips. Reusing a fixed attention mask once the history filled reduced the median update from 4.22 to 4.04 ms at an 80 ms step. The comparison alternated execution order over six rounds. The optimization was enabled for the primary replay. It showed no benefit at 40 or 20 ms.

On prerecorded audio, scanning the first half second took under 100 ms on 10,596 of 10,610 clips for Earlybird and 10,573 for Nemotron. With up to a second of read-ahead, each missed a later deadline in one clip. These simulations exclude download, decoding, cold start, device output and playback restarts. The scan can happen before playback when the samples already exist. A live stream must first wait for that speech.

## Two checks against earlier results

**Continuous recording.** In a real-clock replay of the same 19-minute, 116-word stream the primary counts at 100, 250 and 500 ms were 1, 55 and 67 for Earlybird vs 0, 22 and 83 for Nemotron. The adaptive counts were 4, 59 and 73. At 250 ms the common Earlybird rule left 44 words completely audible vs 28. The median update time was 5.08 vs 15.76 ms. For the 72 words both matched, Earlybird was 92 ms earlier at the median. Evaluating every 40 or 20 ms in separate full-speed replays gave the same 57 passes as every 80 ms at 250 ms, with throughput falling from 20.6× to 9.8× and 4.4×. Keep the 80 ms clock until the denser decisions earn their cost.

**Original stock study.** On the 385 words in the original subset, adaptive Earlybird covered 228 at 250 ms vs 176 for stock. It recovered 41 of the 76 opportunities in the [forecast](EARLYBIRD_PILOT.md) and 53 others while losing 42 previous successes. Ordinary alerts fell from 17 to 11. Exposed target time from the first matching edit rose from 58.56 to 63.78 seconds. At 100 ms both passed 32, with just 12 successes in common. Coverage at 250 ms exceeded the estimate. The goal of improving coverage without exposing additional speech remains open. At a common 8 ms cost, the new fixed rule covered 220 vs 231 for stock Earlybird. The observed improvement over stock includes a large runtime advantage over its CPU decoder.

## What ran on the Mac

I used the released Earlybird speech encoder and replaced its transcript decoder with a detector for five sound classes covering six English spellings. A small causal classifier reads intermediate speech features. It predicts the word class at different times after onset and whether the word is still in progress. No transcript, future audio or Nemotron model is needed during inference. Unfinished attention states at the edge of the audio are discarded and rebuilt as speech arrives.

Four independent classifiers trained on 30,768 retained podcast clips with 8,268 timed words. Run 1 learned several deadlines. Run 2 learned just the later ones. Run 3 added soft training labels from Nemotron. Run 4 varied the starting time of successive 80 ms input blocks. Run 5 continued from the best run 4 classifier and fine-tuned the last two of six speech layers along with the classifier. Only this fifth run changed the speech encoder.

Varying the training clock raised development coverage from 468 to 509 of 764 at 250 ms. Adapting the speech encoder raised it to 526. The teacher run reached 462. With the same initial alerts, letting the active-word signal extend a mute raised run 5 to 556. The gains from timing, speech adaptation and ending the mute correctly are distinct. These are development comparisons at a common 8 ms compute allowance.

The four classifier fits ran on the Mac GPU via PyTorch MPS. They each took 12 epochs of 500 batches. The two-layer update ran in MLX for two epochs and 2,722 optimizer steps, taking 22.5 minutes including validation. Its recorded MLX peak was 753 MiB, which excludes other processes and memory outside that allocator. Training and evaluation stayed on the Mac. No remote jobs ran.

### Evaluation rules

- A pass needs a first alert of the right class, with its edit continuing through the end of that occurrence. An unrelated mute that happens to overlap earns no credit. An alert can count once. The F-word and its inflected form share a class.
- **Strict** requires silence from the annotated start. **First sound allowed** includes strict passes and permits the opening phoneme to pass when its end could be estimated. Missing transitions require strict coverage. Audible time counts everything left, including that allowed opening.
- The primary setting makes one decision every 80 ms. The 100, 250 and 500 ms values are added playback delay. They determine how far back a new decision can change buffered samples. The editor charges measured processing and queue time, reserves 20 ms and rounds to 20 ms blocks. It mutes through 240 ms after the triggering input tick.
- We chose the weights, rule and optional variations on 9,196 development clips. The selection prioritized 250 ms, with a maximum of 20 false alerts across 8.14 ordinary hours for the primary comparison. The standard comparator was the saved 4-bit Nemotron Staged + text system. The same speech, order and scoring rules were used. Measurements were taken at different times and can reflect other load on the Mac.
- The continuous replay preserves history across the whole recording and includes actual dispatch time. Isolated clips restart history and use a queue built from each measured step. Both share speech with the stock comparison. The clip counts cannot be combined.
- Word times are automatic, many on an 80 ms grid. PocketSphinx estimates the first sound. A successful timing score does not establish that listeners cannot recognize the word. The six word forms cover a limited vocabulary, and the test recordings have been used in earlier studies.

## Does the pattern hold on other speech?

I tested the frozen rules on [four other speech sets](EARLYBIRD_LOCAL_TABLES.md#transfer-beyond-the-podcast-clips) already on this Mac. Each system had an 8 ms processing allowance per update. Covered permits the first sound. Uncut means the entire word got through. A late partial edit can leave a word in neither column. Earlybird processed batches of causal prefixes in the same input order as Nemotron. On long calls, consecutive windows agreed exactly on the overlapping predictions checked, and the alert cooldown continued across windows.

| At 250 ms | Words | Earlybird covered | Nemotron covered | Earlybird uncut | Nemotron uncut |
| --- | ---: | ---: | ---: | ---: | ---: |
| DC interview segments | 172 | 68 | 57 | 86 | 44 |
| Common Voice read speech | 137 | 35 | 16 | 86 | 100 |
| Complete calls | 16 | 2 | 1 | 11 | 9 |

Removing the largest interview leaves 63 words. Earlybird covered 16 vs 12 but let 38 through completely vs 23. At 500 ms on all interviews, Nemotron covered 127 vs Earlybird's 80. Read speech favored Earlybird at both 250 and 500 ms, although 86 of its 137 targets were the same word. Neither detector performed well on calls. Those 34 calls contained only 16 targets. On 5.40 hours of separate clean narration Earlybird generated ten false alerts and Nemotron six. These samples differ in vocabulary, speaking style and timing quality. They were used in earlier studies and do not establish performance on new shows.

## Is the training code ready for a GPU comparison?

The [portable PyTorch implementation](../detection/bird_torch.py) can update the same final two speech blocks and classifier, with 3,137,008 trainable parameters. On this Mac's CPU, changing later audio left earlier predictions unchanged in the synthetic check. Gradients reached the intended weights and a round trip preserved every saved weight. The [standalone check](../artifacts/detection/earlybird-pilot/cutline-torch-check.zip) includes the weights, code and notices. It runs on generated noise without any recordings.

The [full CPU comparison](../artifacts/detection/earlybird-pilot/torch-check-cpu-dev.json) replayed 553,664 updates across 9,196 development clips. Using the identical threshold, FP32 PyTorch and the saved MLX results agreed on the complete alert sequence for 9,192 clips. Two ordinary clips and two positive clips differed. At a common 8 ms cost, PyTorch covered 6, 525 and 567 of 764 words with the first sound allowed. MLX covered 6, 526 and 567. Both made 15 similar-sounding errors. PyTorch made 22 ordinary false alerts vs 20 for MLX. This exceeds the calibration budget by two.

For the next experiment, test [the synthetic check](EARLYBIRD_LOCAL_REPLAY.md#verify-the-portable-training-graph-locally) on CUDA first. Repeat development calibration on the intended inference runtime before locking thresholds. No CUDA test, cloud training, credential creation or upload took place in this pilot.

## What to test next

**Recover missing alerts before reducing update size.** In a diagnostic that merged the two saved sets of mutes at 250 ms, Nemotron rescued 67 of the 299 words Earlybird left untouched and partly covered 101 more. The cost was 54 separate ordinary interruptions vs 34 for Earlybird alone and 24 for Nemotron alone. These are playback interruptions after merging cuts. They can differ from false-alert counts. Combining two recorded schedules also ignores competition for compute.

**How much signal is available?** On development speech, the primary Earlybird setting let 161 of 764 words through uncut at 250 ms. Reviewing up to 60 weaker predictions per ordinary hour revealed opportunities to cover 88 of those 161 after the opening sound. An extra 20 ms of verification reduced that number to 78, and 80 ms reduced it to 44. At 500 ms, 89 of 147 untouched words had an opportunity at 20 ms of extra cost. These are [optimistic ceilings](EARLYBIRD_LOCAL_TABLES.md#can-weak-predictions-help-recover-misses) using the correct word and its timing in hindsight. No verifier has demonstrated these gains. Simply lowering the threshold gave 251 ordinary false alerts vs 20 and 109 similar-sounding errors vs 15.

The [follow-up plan](RESEARCH_IDEAS.md) uses a second, lightweight decision on the same speech features, ideally within 20 ms. Train it on held-out predictions from training groups and hard clean examples. Keep both stages within a shared false-alert budget. Score early coverage, fully audible words, exposed time beyond the first sound and clean interruptions together. Confirm on unseen shows with reviewed timing. Only then test a smaller or quantized runtime.

[Measurements](EARLYBIRD_LOCAL_TABLES.md) · [Selection protocol](EARLYBIRD_LOCAL_PROTOCOL.md) · [Local commands](EARLYBIRD_LOCAL_REPLAY.md) · [Saved dashboard](../artifacts/detection/earlybird-pilot/results.html) · [Listen offline](../artifacts/detection/earlybird-pilot/listen/index.html) · [Paired word outcomes](../artifacts/detection/earlybird-pilot/serial/prefix-10610/pairs.csv) · [Raw scores](../artifacts/detection/earlybird-pilot/serial/prefix-10610/report.json)
