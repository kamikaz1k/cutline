# Checking every 20 ms with Nemotron

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

December 28–29, 2026 · [Read the story](CUTLINE_STORY.md) · [Read on your phone](LOCAL_DEMOS.md#cadence) · [Listen privately](LOCAL_DEMOS.md#cadence) · [Dashboard](LOCAL_DEMOS.md#dashboard) · [Tables](CADENCE20_TABLES.md) · [Replay](CADENCE20_REPLAY.md) · [Hugging Face recommendation](HUGGING_FACE.md)

**Keep the 20 ms detector as the 100 ms research candidate.** It gained 54 timely mutes on isolated podcast clips and another comparison on 116 of those same words also favored it. It still failed on 782 of 938 targets. At 250 ms there is a quality tradeoff worth listening to. At 500 ms keep the staged system. Leave the player defaults alone.

## The strongest previous result at each delay

All three comparisons use the first-phoneme allowance. A correct-class alert has to mute from the end of the first sound through the end of the word. A few milliseconds of exposed second sound, an early ending, and a complete miss all fail this test. Silence caused by a different alert earns no credit. Eight words without an opening boundary require complete coverage.

The new detector takes **320 samples every 20 ms**. A separate 10 ms grid determines where a mute can begin. Each test retains 20 ms of playback safety. The numbers 100, 250 and 500 are added playback delay, independent of past context. These clip replays use simulated queues with explicit processing costs. The continuous test below uses measured sequential processing.

| Delay | Historical leader | On time / 938 | New rate | Gained / lost | Ordinary false alerts | Soundalike false alerts | Extra on target clips |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 ms | Adaptive Earlybird | 102 → **156** | 16.6% | 108 / 54 | 26 → 24 | 9 → 4 | 11 → 11 |
| 250 ms | Tuned Nemotron, matched | 597 → **602** | 64.2% | 84 / 79 | 22 → 21 | 8 → 5 | 16 → 13 |
| 500 ms | Staged Nemotron with text | **741** → 700 | 74.6% | 62 / 103 | 26 → 20 | 13 → 5 | 20 → 17 |

The [locked plan](CADENCE20_PROTOCOL.md) counts alerts before merging. Both control sets must pass separately. The primary model met those ceilings on the original clips at every delay. It also met the stricter third check on extra alerts in positive clips. All three settings using the more permissive budget exceeded their ordinary ceilings. None were substituted. The ordinary group has 8,326 clips and 10.357 hours. The 1,390 soundalike clips cover 1.875 hours. Thirteen unaligned positive clips count in neither group.

**Same detector with the original 20 ms mute grid.** On-time counts were 94 → 142 at 100 ms, 589 → 599 at 250 ms and 739 → 698 at 500 ms. The original 250 ms leader was the direct second classifier with 31 ordinary and 15 similar alerts. Finer cuts change none of the new alerts. The stronger 597 used in the first table was an exploratory earlier result. We specified both comparisons before this run.

## What changed in the audio

| Delay | Full mute by the matching alert | Fully audible after all cuts | Residual audio past first sound | Muted outside marked targets on positive clips |
| --- | ---: | ---: | ---: | ---: |
| 100 ms | 1 → 3 | 499 → 389 | 149.38 → 119.35 s | 112.97 → 116.42 s |
| 250 ms | 230 → 312 | 245 → 238 | 59.62 → 60.88 s | 118.36 → 147.36 s |
| 500 ms | 721 → 681 | 101 → 222 | 33.95 → 50.63 s | 330.08 → 288.48 s |

**100 ms.** The two F-word forms gained 35 timely mutes and “shit” gained 26. “Damn” fell from nine to two out of 78. Across all targets the new system had 354 without a matching alert, 408 that were already late at zero computation, 17 that first missed because of processing and three short edits. Free processing at the same decision times would reach 173. The main opportunity is earlier reliable evidence.

**250 ms.** The 82 additional full mutes are more convincing than the five additional timely ones. The paired 95% change for full coverage is +6.00 to +12.77 percentage points. It also removed 29 more seconds outside target spans, with a paired interval of +16.59 to +42.79 ms per target. That time can include silence. It is a cost to inspect by ear. At this delay 235 targets had no matching alert.

**500 ms.** The new system matched 710 targets against 877. The original made 741 timely edits, compared with 700 for the fine-tune. The original also left fewer words completely audible.

**Follow-up on spelling.** The original included the transcript check throughout this experiment. Removing its text alerts and retaining the recorded processing costs left exactly the same 741 timely words. On 726 of these the direct sound score cleared the threshold. The other 15 needed the second sound check. Removing text reduced total matches from 877 to 788. Of the 89 additional transcript matches, 45 triggered a partial cut and 44 came too late to touch the word. The text check added one ordinary false alert and 53.66 seconds of muting outside marked words on target clips. [What each check did](../podcasts/Tuned.md#what-did-the-transcript-contribute) · [Try different lookaheads](LOCAL_DEMOS.md#dashboard).

## Isolate the clock

Each cell shows timely words · ordinary / soundalike false alerts. Both 80 ms controls still pay for computing the new 20 ms representation. One gets independently chosen thresholds and smoothing. The other keeps the rapid rule, history and smoothing but may act only every fourth tick.

| Delay | Recalibrated 80 ms | Every fourth decision | All 20 ms decisions |
| --- | ---: | ---: | ---: |
| 100 ms | 105 · 21 / 5 | 106 · 15 / 2 | 156 · 24 / 4 |
| 250 ms | 601 · 24 / 5 | 540 · 15 / 4 | 602 · 21 / 5 |
| 500 ms | 707 · 19 / 3 | 646 · 16 / 4 | 700 · 20 / 5 |

At 100 ms the rapid system beat the recalibrated control by 51 words **with three more ordinary alerts**. The historical comparison met the requested limits. It combines a new architecture, training and decision clock. We cannot credit all 54 extra words to cadence alone. Of the 108 new passes, 29 relied on a decision between regular ticks where even an instantaneous response at the next standard tick would be too late.

A second check kept every model score unchanged and let the detector act once every 80 ms starting on the first, second, third or fourth tick. Those schedules passed 106, 108, 68 and 104 words at 100 ms. Across the four schedules, 158 different words passed at least once. Only 48 passed on all four. All 156 rapid passes can be found somewhere among the slower schedules, but choosing a different schedule for each word would require hindsight. This is a timing advantage with the same evidence.

## Keep the state across clips

We replayed 236 already tested excerpts as one uninterrupted 19 minute 17 second recording on the M1 Max. This keeps all decisions causal. It changes surrounding context, alignment, service time and matching opportunities at the joins. The comparison uses the same historical clip leader at each delay, with 10 ms edits. The 116 words are a subset of the 938.

| Delay | On time / 116 | Entire word | Fully audible | Ordinary / similar alerts | Audio removed on controls |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 4 → **14** | 0 → 1 | 74 → 63 | 1 / 1 → 0 / 1 | 0.94 → 0.53 s |
| 250 ms | 54 → 57 | 19 → 30 | 45 → 44 | 2 / 1 → 3 / 1 | 1.57 → 2.52 s |
| 500 ms | **83** → 73 | 79 → 72 | 12 → 42 | 3 / 0 → 3 / 1 | 3.29 → 3.57 s |

**Only 100 ms improved within both alert limits in both tests.** At 250 ms Direct also reached 59 with the original edit grid and 1 / 1 alerts. It had a [59–62 bound](NEMOTRON_FINETUNE_TABLES.md#same-uninterrupted-excerpts-with-10-ms-starts) for finer cuts. The new system trails that whole range. On the 20 ms editing grid the corresponding comparison is 59 → 56 with two extra ordinary alerts.

A single stream of 58,016 updates, including padding, consumed **10.31 ms mean active compute per 20 ms input**. Light updates averaged 7.36 ms and full ones 19.18 ms. The simulated queue charged the measured time at each update. Median delay from the end of an input block through processing was 7.80 ms and p99 was 32.19 ms. A burst reached 820 ms, with 65 consecutive updates waiting over 250 ms including their own processing. Faster than real time on average does not ensure uninterrupted sound under load. This run excludes intentional pauses, rendering and hardware scheduling. The listening page plays saved comparisons. [Cutline Pods build 6](../podcasts/Tuned.md) also runs the fine-tune directly in its full episode player.

The clip estimate charges the previous FP16 trace plus 1 ms on deep ticks and 8 ms on intermediate ticks. Replaying the measured costs at twelve different positions instead gave 148–154, 596–601 and 697–700 on the three budgets. The 100 ms advantage survived. The 250 ms ranking depends on processing. See the [common-cost comparison](CADENCE20_TABLES.md#computation-and-continuous-playback) too.

## Sensitivity and independence

Linked-group bootstrap intervals for the primary 10 ms edits are +2.44 to +9.08, −1.69 to +3.99 and −8.49 to +0.51 percentage points. Leaving out each of the 34 target-bearing groups gives net changes of +35 to +56, −2 to +9 and −44 to −20. Three groups supply 573 targets. These are descriptive checks on a familiar benchmark. The intervals exclude uncertainty from repeated experiments, alignment errors and training seeds.

The ordinary false-alert rate difference could be positive at each delay. At 100 ms it spans −1.79 to +1.79 alerts per hour. Only one ordinary clip triggered both systems. Twenty-three newly triggered and 25 stopped triggering. The soundalike intervals favor the rapid detector at 100 and 500 ms. At 250 ms the upper endpoint reaches zero. Score new episodes before claiming equivalent or lower false alerts in deployment.

Moving the first-sound boundary 40 ms earlier gave 43 → 101 at 100 ms and 505 → 560 at 250 ms. Moving it 40 ms later gave 125 → 238 and 639 → 635. On 263 words with closely agreeing automatic alignments, the 250 ms result was 192 → 185. Keeping the same decisions but using the alternate alignment gave 189 → 183. That subset does not settle what a listener can hear.

### Recording offsets

[Timing plan](CADENCE20_SHIFT_CHECK.md) · [All offsets and paired controls](CADENCE20_TABLES.md#shift-the-waveform)

All 8,268 training, 764 development and 938 timed test onsets are multiples of 80 ms. We added 20, 40 or 60 ms of actual silence to each recording, moving labels equally, and recomputed the complete model with fixed settings. We compare like-for-like shifted controls for that diagnostic. Of the earlier leaders, we also reran adaptive Earlybird at 100 ms.

Each cell shows on-time words · ordinary / soundalike alerts, using 10 ms cuts. The final columns count individual words. Each row contains four views of the same 938 targets.

| Delay | Original | +20 ms | +40 ms | +60 ms | Pass all four | Pass some only | Pass none |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 156 · 24 / 4 | 155 · 19 / 6 | 141 · 25 / 5 | 150 · 27 / 4 | 106 | 98 | 734 |
| 250 ms | 602 · 21 / 5 | 601 · 24 / 3 | 614 · 27 / 4 | 596 · 26 / 5 | 548 | 105 | 285 |
| 500 ms | 700 · 20 / 5 | 692 · 22 / 3 | 698 · 23 / 4 | 689 · 25 / 5 | 651 | 87 | 200 |

At 100 ms, 50 of 156 originally successful words failed at least once after shifting. Compared with the recalibrated 80 ms rule on each corresponding recording, fast decisions gained 51, 44, 30 and 41 timely words. They cost three more ordinary alerts in the original, two more soundalike alerts at +20, and more of both at +40 and +60. The faster detector protected 106 of the same words all four times. The recalibrated control protected 44 and the every-fourth rule protected 60.

At 250 ms the gain against the recalibrated rule ranged from −4 to +22. At 500 ms it ranged from −8 to +20. A small change in how the stream starts can reverse the ranking. Randomize the alignment in the next training run and measure uninterrupted speech before changing defaults.

**What if we need the same alert ceilings at every offset?** We made a [supplementary check of all 18 locked rules](CADENCE20_TABLES.md#sensitivity-to-the-original-alert-ceilings) using saved scores. The 100 ms primary setting stayed within the original 26 / 9 ceilings in three of four alignments. At +60 ms it made 27 ordinary alerts. At 250 ms only the original met both ceilings. At 500 ms all four met both. These are fixed ceilings taken from the original clips.

The stricter 100 ms setting stayed within both ceilings all four times, covering 114–126 words, with only 77 passing every time. It exceeded the third ceiling for extra alerts on positive clips twice. On the 116-word continuous check it gave 11 timely mutes, with 3 / 1 false alerts versus Earlybird’s 1 / 1. The primary setting gave 14 and 0 / 1. No 100 ms preset passed both the fixed ceilings across every offset and the two limits on continuous playback. These additional comparisons were made after seeing the primary offset results. The preset choices remain unchanged.

### Rerun the 100 ms leader at the same offsets

We asked a different question in a [follow-up](CADENCE20_EARLYBIRD_CHECK.md). How many words did the 20 ms model recover at each start time compared with Earlybird on the same input? Both classifiers, processing clocks and thresholds stayed frozen.

| Leading silence | On time out of 938 | Gained / lost | Ordinary | Soundalikes | Extra on target clips | Within both limits |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 ms | 102 → 156 | 108 / 54 | 26 → 24 | 9 → 4 | 11 → 11 | Yes |
| 20 ms | 108 → 155 | 103 / 56 | 24 → 19 | 9 → 6 | 12 → 9 | Yes |
| 40 ms | 86 → 141 | 94 / 39 | 30 → 25 | 10 → 5 | 11 → 8 | Yes |
| 60 ms | 109 → 150 | 89 / 48 | **22 → 27** | 11 → 4 | 11 → 12 | **No** |

**Earlybird protected 21 words at all four starts. The new detector protected 106.** Fifteen of these were shared, 91 became consistent and six lost that protection. Even at +60 ms, counting the two kinds of false alert together would suggest an improvement from 33 to 31. The ordinary-speech limit catches that regression. None of the three existing presets met both matched limits at every start.

This was exploratory. The original reference uses its stored single-stream outputs. At that alignment the batched replay changed four alert sequences in 10,610 clips. On the three extra alignments we used the single-stream implementation for all 2,353 clip views that exceeded the threshold or fell at most one score unit short. The largest measured score discrepancy was 0.263 on the original alignment. The other quiet views remain batch estimates. The [appendix](CADENCE20_TABLES.md#earlybird-on-the-same-shifted-clips) includes both sets of results and paired intervals.

## What ran on Modal

One H100 trained the new classifier for five epochs and then the classifier and all 24 speech blocks for seven more. The first eight blocks keep four staggered histories. Deeper blocks refresh one of them every 80 ms. The classifier combines fresh layer-eight evidence with the last outputs at layers 12, 16, 20 and 24 and estimates 15 types of timing or activity evidence across five classes. The convolutional front end stays fixed.

The worker recorded 6,612 batches in 774.98 seconds including preparation. The 9.504 GB training upload took 875.86 seconds. Modal reported **$0.97161290** for H100, CPU and memory. No development or test audio, transcripts or raw training audio went to Modal. Both checkpoints were verified locally, the temporary cloud volume was removed, the app stopped and the temporary local profile was removed.

All 18 development choices selected epoch eight. At 20 ms its primary scores were 130 / 526 / 581 of 764. Training loss fell from 0.01504 to 0.00808 by epoch twelve while development scores fell to 92 / 418 / 465. The test used only epoch eight. This is one training run with two saved checkpoints.

## Listen and verify

On the [private page](LOCAL_DEMOS.md#cadence) choose a delay and tap **Listen**. The 51-second player compares previously computed edits on the same samples. Under **Try eight blind comparisons** each delay has a gain and a loss. Two additional clean clips show a new and a removed false edit at 250 ms. The model identities are randomized within each pair and votes stay in memory. These handpicked excerpts come from eight linked groups. Use them to compare how the edits sound. The recordings include explicit language.

The [appendix](CADENCE20_TABLES.md) is generated from the saved traces. The [replay guide](CADENCE20_REPLAY.md) covers scoring, the standalone metric, waveform checks and the one-stream detector. The [publication note](HUGGING_FACE.md) explains what the local draft contains. No material was posted.
