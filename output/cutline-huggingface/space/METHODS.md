# How to read the Cutline results

## Podcast playback in Build 12

The podcast panel measures **what got edited** by the Swift player. A local file lets a detector inspect upcoming speech. The preview limits which future samples can inform the cut. It is independent of startup time, scan speed and the amount waiting in the playback queue.

- The M1 Max Mac processed a 1,157.26 s mix of NaturalVoices podcast excerpts with 116 marked words and 120 clean clips. We measured the actual merged edits against the original word times. A neighboring cut may cover a word even if the detector predicted a different one.
- Whole-word scoring requires a cut to span the complete word. First-sound scoring allows the opening phoneme and requires everything after it to be covered. Changing the scoring rule leaves the audio unchanged.
- A clean clip counts once if any cut overlaps it, including spillover. Clean audio lost sums those overlaps. A cut that touches no marked target at all is an unmatched cut. One cut may touch several clips.
- TinyASR uses one unchanged [Telegram en-ru-uk pack and Silero VAD](https://huggingface.co/TelegramMessenger/TinyASR) on the CPU. With 3 s of lookahead it decodes overlapping 4.8 s windows every 1.6 s. A guarded region gives words near the boundary time to finish. It pads estimated word boundaries by up to 320 ms on each side. Nemotron reaches back by the selected lookahead and forward 240 ms from an alert.
- Separately, an iPhone 17 Pro processed a 50.97 s sample with eight marked words and four clean clips. We scored whole words only. The first processed block is a local processing measurement. Network speed and queueing also affect audible startup.

Read the [full playback report](https://github.com/kamikaz1k/cutline/blob/master/docs/PODCAST_PLAYBACK.md) and [six-row CSV](https://github.com/kamikaz1k/cutline/blob/master/docs/podcast-playback.csv). The suffixes `_ms` and `_s` mean milliseconds and seconds. Scan speed is audio duration divided by processing time. The first-sound field is empty for the phone runs. These are single runs on reused material. Results on other shows are uncertain.

## Live timing study

The rest of this document and the two local CSVs describe the earlier 938-word experiment. The player results above and the live test below have different rules.

## Question

With the first phoneme allowed through, how many timed target words can one correct mute protect at 100, 250 and 500 ms of added playback delay? Improve on the previous leading count without raising false alerts on either ordinary controls or deliberately selected clean soundalikes. Each alert counts before merging audio edits. An extra alert on a clip that already contains targets is reported separately.

A delay is the amount of audio awaiting playback. A decision interval is the time between opportunities to act. The edit grid limits where the mute can start. A detector may keep earlier audio as context. It gets no access to later samples in this task. For a prerecorded episode a player could also run ahead. The benchmark deliberately restricts the detector’s input to the prefix available at each step.

## What was compared

We used English podcast excerpts from the [NaturalVoices VC 870 h release](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h) at revision `cf8532b9fa1875eada6af5d76bd39c882c8ed90b`. All 1,657 source recordings in these splits had the `cc-by` tag in our saved copy of the [project source table](https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv). We used anonymous [SPARC](https://huggingface.co/datasets/timtsapras23/SPARC) recording links to keep known groups together. We excluded duplicate audio across splits. Missing speaker links and repeated shows remain possible. Recording-level tags describe our selection. This release distributes no recordings.

| Partition | Clips | Recordings | Timed occurrences |
| --- | ---: | ---: | ---: |
| Train | 30,768 | 1,152 | 8,268 |
| Development | 9,196 | 244 | 764 |
| Test | 10,610 | 261 | 938 |

The test has 881 timed positive clips, 13 untimed target clips, 8,326 ordinary controls and 1,390 soundalikes. Untimed positives never count as clean controls. The test vocabulary covers six whole-word forms across five sound classes. Two related forms of the F-word share one output. This is a vocabulary test, with no assessment of intent or context-dependent offensiveness. Automatic alignment provided the labels. PocketSphinx supplied a first-sound estimate for 930 targets. Eight require complete coverage.

We trained an additional classifier and updated 24 speech blocks derived from the MLX version of Nemotron. Four staggered causal histories let the first eight blocks process new evidence every 20 ms. Blocks 9–24 run on just one history, every 80 ms. The classifier reads layer 8 and the last available layers 12, 16, 20 and 24. The frozen acoustic front end uses 16 kHz mono samples. A 20 ms block contains 320 samples. We verified that changing future samples left prior scores unchanged on prefix checks.

A single run used five classifier-only epochs and seven joint epochs. We scored two checkpoints on development data. We evaluated 2,160 combinations of decision interval, delay, sensitivity, score, smoothing, class penalty and ending rule across these checkpoints. The development objective rewards timely and complete mutes and penalizes fully audible misses, residual speech, extra alerts and collateral cuts. All 18 choices selected epoch eight. No additional settings were chosen on the test scores. The test was already familiar from earlier projects.

The validation ceilings below give counts of ordinary / similar false alerts. Each preset has its own rule, so moving between them can change which words trigger. They need not be nested.

| Delay | Stricter | Primary | Less restrictive |
| --- | ---: | ---: | ---: |
| 100 ms | 9 / 3 | 14 / 5 | 20 / 7 |
| 250 ms | 10 / 4 | 16 / 6 | 21 / 9 |
| 500 ms | 9 / 4 | 14 / 7 | 20 / 9 |

## Using the metric

Run `python3 -B metric.py` for the numerical example. To evaluate another model, supply your own word intervals and the detector's committed decisions. All timestamps in a call use the same clock in milliseconds. Give the actual mute end after causal extensions and clipping to the recording length. The detector must supply it without using reference labels.

```python
from metric import Alert, Word, score

words = [Word("A", start=0, end=320, first_end=130)]
alerts = [Alert("A", heard=200, wait=8, mute_end=440)]
result = score(words, alerts, delay=100, grid=10)
assert result["words"][0]["on_time"]
assert not result["words"][0]["whole"]
```

Match alerts in order of audio heard. Claim the oldest unclaimed reference of the same class whose start has arrived and whose end is no more than 1,000 ms in the past. Pair before testing coverage. An early wrong-class mute or a second alert cannot repair a missed deadline in this metric. An unrelated mute does still affect the fully audible count.

The earliest legal cut starts at the next allowed grid position at or after `heard + wait + 20 − delay`, clamped at zero. The 20 ms term reserves playback safety. For the example this gives 128 ms rounded up to 130. A 20 ms edit grid would round to 140 and fail. A successful mute starts no later than the first phoneme boundary and continues to the end. A full mute begins no later than the word onset. Count every unmatched decision on negative clips, even two decisions that produce a single edit. The helper evaluates individual decisions with supplied end times. It does not train a detector, estimate word times or regenerate private predictions.

For the new model we suppress repeated alerts for the same class for 720 ms. A primary mute initially extends 240 ms after the alert. The active-word signal may extend it using evidence from the next 400 ms, only if each extension arrives before the currently protected interval expires. The 100 ms rule uses an activity margin of −3 and 80 ms of padding. The 250 and 500 ms rules use a margin of 1 and 160 ms of padding. Decisions and ends stay on their own clocks even when the mute start grid changes.

## Data dictionary

### aggregate.csv

One row per edit grid, delay and role. All rows use the same targets. The original 20 ms editor and the 10 ms version preserve the same 20 ms safety allowance. Compare rows at the same grid and delay.

- `prior` is the historical reference. Adaptive Earlybird at 100 ms, staged Nemotron with text assistance at 500 ms. At 250 ms it is Direct under the original grid and the previous matched Nemotron fine-tune under the finer one.
- `old` is the previous tuned Nemotron at its matched preset. At 250 ms on the finer grid this duplicates `prior` intentionally.
- `fast` acts every 20 ms. `thin` uses exactly the same smoothing, rules and thresholds but can act or extend only once in four. `slow` uses an independently calibrated rule, smoothing only the 80 ms samples. All three pay for the same rapid representation.
- `strict`, `primary` and `matched` identify the three development budgets in order of increasing tolerance.
- `on_time`, `whole_word`, `fully_audible` and `class_matched` overlap. They count protected words, fully protected words, completely untouched words and class matches including late ones. Only the first is the primary score.
- `ordinary_fp` and `soundalike_fp` are alert counts on 10.357 and 1.875 hours respectively. Divide by the corresponding hours for a rate. The deliberately selected challenge pool is not representative of ordinary listening.
- `unmatched_on_positives` counts extra decisions on timed positive clips. `within_both_limits` compares the two negative counts to `prior`. `within_all_three` additionally checks the extra count.
- `ordinary_muted_ms`, `soundalike_muted_ms`, `outside_target_ms` and `residual_after_phone_ms` use the union of cuts. The latter two measure cuts outside the marked spans on timed positive clips and target audio exposed after the allowance.
- `gained` and `lost` are paired changes against `prior`. Coverage intervals use 5,000 paired resamples of linked groups and are in percentage points. There are 34 target-bearing groups, three of which supply 573 words. Repeated use of this test and the uncertainty of automatically aligned labels are outside the intervals.
- The primary clip clock uses archived per-input FP16 costs plus 1 ms on deep updates and 8 ms on the others. Unfinished work carries forward. The queue resets at the start of each clip. Historical models keep their own recorded or estimated clocks. The common and slower timing columns only appear for the original edit grid. Common gives each update 8 ms. Slower multiplies the full cost by 1.5 and charges 14 ms for the others. Empty cells are unmeasured.

### checks.csv

Roles without a sensitivity suffix use the primary setting. `joined` replays a 19 minute 17 second montage of 236 excerpts from the test set containing 116 targets. All methods see the same samples. The new model uses serial Mac inference. The 80 ms controls replay that same queue. The reference remains the clip leader at each delay and grid, even when another detector did better on this smaller subset. At 250 ms Direct reached 59 under the original grid with one ordinary and one soundalike alert. Its finer-grid score lies between 59 and 62 because not every historical processing time survived.

`shifted` reruns the acoustic model on each clip with 0, 20, 40 or 60 ms of leading silence, shifting labels equally. No speech is removed. Control hours and timing assumptions stay fixed. These are 938 repeated targets, never 3,752 independent observations. No historical scores from other alignments are used as matched comparisons.

The first 96 rows cover the planned joined and recording-offset checks. The remaining 70 rows are exploratory. Sixteen rows check adaptive Earlybird at the same offsets at 100 ms. It was the historical reference for the only delay showing an improvement within both alert limits on the isolated and joined clips. We also included 48 offset rows for the already locked strict and less restrictive rules on both decision clocks, plus six joined rows for the same rapid rules. These last 54 rows use 10 ms cuts. Neither comparison changed a threshold, selected a checkpoint or replaced a primary setting.

For Earlybird, `adaptive-batch` is an independent batched replay with the original single-stream processing costs. The `adaptive` rows use the stored single-stream scores at zero offset. At the other three offsets, we reran all possible triggers within one score unit below the alert threshold or higher in the single-stream implementation. We used its scores for both the alert and the end of the mute. The original batch and single-stream scores allowed us to check the size of arithmetic differences across 710,968 updates. The remaining quiet views are still batch estimates. The margin check is empirical. Only compare the rapid detector to the previous model at matching offsets.

In both parts the final two alert columns are ordinary and soundalike counts. On the uninterrupted stream they are assigned by the unmatched decision’s input tick. A spill into another clip can affect the audible result without changing that count. Hardware, load and rendering can change timing. The study does not measure phone or Neural Engine performance.
