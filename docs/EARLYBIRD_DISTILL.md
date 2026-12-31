# Can a 26 MB Earlybird learn Nemotron’s decisions?

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

29 December 2026 · [Phone choices](PHONE_VALIDATION.md) · [Five runs](LOCAL_DEMOS.md#dashboard) · [Listening tradeoffs](LOCAL_DEMOS.md#dashboard) · [Protocol](EARLYBIRD_DISTILL_PROTOCOL.md) · [Reproduce locally](PHONE_REPLAY.md#e02-stages)

**The small model learned something useful from Original. It still missed the target at all three previews.** With 500 ms of preview, the best development pick gained 48 timely catches over the same classifier design trained on labels alone. It finished 56 words short of the compact milestone. The older 24.3 MB Earlybird caught 15 more, although it also triggered more often on clean speech.

## The test that decides the milestone

These are results on 938 marked words under the **original research timing**. They charge for processing and reserve 20 ms for playback. The [listener comparison](PHONE_VALIDATION.md#catch-more-words-or-have-fewer-interruptions) separately simulates a podcast with edits ready ahead of playback.

| Preview | Leader | Goal | Selected Earlybird | Ordinary alerts / limit | Soundalikes / limit | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 500 ms | 741 | 704 | 648 | 19 / 26 | 8 / 13 | 56 short |
| 250 ms | 602 | 572 | 546 | 16 / 21 | 7 / 5 | 26 short, 2 excess alerts |
| 100 ms | 156 | 149 | 123 | 10 / 24 | 9 / 4 | 26 short, 5 excess alerts |

No combination among the [30 locked test settings](PHONE_VALIDATION.md#student-comparison-on-the-familiar-benchmark) passed all three requirements. The 95% goal refers to the fraction of the leader’s catches retained. Even meeting that goal at 100 ms would have covered only 149 of 938 words.

### Did a second teacher or more features help?

| Preview | Labels | Original | Tuned | Both | Both + features | Effect of adding features |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 ms | 600 | **648** | 594 | 631 | 634 | +3 |
| 250 ms | 531 | 559 | **546** | 514 | 526 | +12 |
| 100 ms | **123** | 106 | 94 | 107 | 114 | +7 |

Bold marks the choice locked on development speech. Each entry uses its own independently selected rule and checkpoint. Counts alone do not show whether both alert limits passed.

- **500 ms.** Original as the only teacher added 88 catches and lost 40 relative to labels alone. That net gain of 48 came with one additional ordinary and two additional soundalike alerts. The paired 95% interval for the coverage difference was +1.8 to +7.7 percentage points. The two-teacher model gained 31 over labels alone with one fewer alert in each control set. Adding features to both teachers gained 55 words but lost 52. Its net edge of three is inconclusive.
- **250 ms.** More features raised the two-teacher result by 12 at the expense of one extra alert in each control. That brought it to 526, still below labels alone. The highest test count, 559 with Original, came with eight soundalike alerts against a maximum of five. The 546-word development pick had seven. Changing the winner after seeing the test would conceal that failure.
- **100 ms.** All four teacher variants had lower coverage than labels alone. The Tuned teacher left 68 fewer words completely untouched than labels alone but covered 29 fewer on time. Touching part of a word and meeting its deadline are different outcomes.

The [paired comparisons](PHONE_VALIDATION.md#did-the-teachers-change-which-words-were-caught) resample speaker groups. They describe one training seed and include several comparisons without a multiple-testing adjustment. These results support single-teacher experiments at longer previews. There is no consistent advantage here from copying more internal features.

### Why the half-second student fell behind

Of Original’s 741 catches, 586 were shared with the student and 155 were lost. The student picked up 62 different words, leaving a net deficit of 93. In the [route audit](PHONE_VALIDATION.md#would-more-time-to-edit-close-the-gap), 147 of the 155 losses came from the teacher’s first sound check and eight from the second. None required spelling. On 145 of the 155, the correct class score stayed below the student’s chosen cutoff throughout the scoring window.

The student had only 664 correct-class matches, including late ones. Perfect editing of every existing match would still leave it 40 short of 704. More preview could help a different policy issue more alerts. Moving only the edges of these mutes cannot solve the problem.

| Marked form | Examples | Original | E02 | Change | Speaker groups |
| --- | ---: | ---: | ---: | ---: | ---: |
| `s***` | 295 | 246 | 170 | −76 | 24 |
| `f***` | 192 | 152 | 125 | −27 | 23 |
| `d***` | 78 | 43 | 34 | −9 | 11 |
| `a******` | 11 | 6 | 8 | +2 | 7 |
| `b****` | 45 | 16 | 21 | +5 | 9 |
| `f***ing` | 317 | 278 | 290 | +12 | 22 |

The `s***` class explains 76 of the 93 net losses. The three largest groups for this word contribute 168 of its 295 instances and 53 of the 76 net losses. The remaining 21 groups still account for a 23-word gap. On this class, Original raised 16 ordinary and eight soundalike alerts. E02 raised four and two. The apparent reduction in unwanted alerts comes largely from the same class where the compact detector misses words. This suggests a future test of class-specific calibration on separate speech. We left this test set and the thresholds unchanged.

Against the **previous 24.3 MB Earlybird** the new detector gained 47 and lost 62, with seven fewer ordinary and four fewer soundalike alerts. The paired 95% interval for the difference in coverage runs from −6.3 to +2.0 points. Neither compact model has established a clear advantage. The class review (`artifacts/detection/student/results/class-review.json`) contains the per-word counts and uncertainty.

## What happened on new speech?

These are the three development picks under **podcast playback timing**, with the first sound allowed. Each preview uses a different small detector. The first three columns of catches use separate speech sources. The ordinary and soundalike columns give unmatched alerts touching real audio. The conversation columns refer to a fourth sample, 16 recordings with four recurring speaker pairs.

| Preview | New podcasts / 22 | Other podcasts / 77 | Interviews / 41 | Ordinary alerts in 5.95 h | Similar alerts in 1.08 h | Conversation / 22 | Extra alerts in 8.92 h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 ms | 16 | 64 | 20 | 9 | 4 | 13 | 26 |
| 250 ms | 17 | 62 | 20 | 8 | 7 | 8 | 34 |
| 100 ms | 6 | 28 | 3 | 3 | 2 | 2 | 29 |

- **500 ms.** E02 and Tuned tied on both podcast sets. Original caught 20 of 22 on the independent podcast set, versus 16 for both. On interviews, Original caught 30, Tuned caught 26 and E02 caught 20. E02 left 21 of those 41 words completely untouched. A single region contributed 30 words.
- **Interruptions.** E02 had four fewer extra alerts than Tuned in the continuous conversations and one more timely catch. [Removing one speaker pair](PHONE_VALIDATION.md#does-the-smaller-detector-interrupt-less-than-tuned) erased both differences. The paired interval for Tuned minus E02 ranged from −0.86 to +2.04 alerts per hour. The counts do not establish that E02 would interrupt less in regular listening.
- **250 ms.** E02 caught 17 of 22 independent words versus Tuned’s 16. With no opening sound allowed, the counts were seven versus nine. E02 also interrupted seven clean soundalikes, versus three for Tuned. Its 17 successes are a reason to keep the model for research, with no clear lead on a new show.
- **100 ms.** The 28 of 77 exploratory catches stand out against Tuned’s 11. These episodes lack complete speaker links. On the independent podcast set, E02 caught six and Tuned caught seven. Neither covered any of those 22 words from the very beginning.

All 16 independent successes at 500 ms, all 17 at 250 ms and all six at 100 ms repeated across the four clip offsets. The different recordings, first-sound definitions and small numbers of speakers matter more for the decision. The [full report](PHONE_VALIDATION.md#details-by-source) separates the recordings and [the dashboard](LOCAL_DEMOS.md#dashboard) lets you change which ones supply each metric.

**Decision.** Keep Original and Tuned as the two phone choices. For the next small-model test, start with [class-specific cutoffs](RESEARCH_IDEAS.md#experiment-priorities) using separate development data. Require both clean control limits, held-out speech and a measured device benefit before replacing either phone model. Keep the weights and the listening recordings private.

## What we changed

A podcast player can read ahead in a file. If the model notices a word within the next half-second, the editor can still silence its beginning. For live audio the player has to wait for that evidence. A 20 ms detector update is how often it can act. A 500 ms preview is how far back it can change a scheduled edit. Keeping earlier audio in memory adds context without adding preview.

We gave five copies of Earlybird the same small classifier and the same timed labels. The first copy only saw those labels. The others also learned from one or both versions of Nemotron. This form of training is called **distillation**. It asks the smaller model to imitate how certain a larger model is, including on examples where two words sound alike. Each model had to work from the audio already available at each update.

| Training signal | What the student gets at that moment | Classifier only | All speech blocks and classifier |
| --- | --- | ---: | ---: |
| Labels only | Word identity and timing | 32.7 s | 151.7 s |
| Original | Labels plus three acoustic scores per class from Original every 80 ms | 36.2 s | 151.9 s |
| Tuned | Labels plus all 15 tasks per class from Tuned every 20 ms | 34.9 s | 151.9 s |
| Both | Labels plus an equal average of the two teachers’ losses | 40.9 s | 152.3 s |
| Both + features | Both teachers plus predictions of their internal speech features | 49.5 s | 153.8 s |

The last row tests whether richer speech information helps beyond the two teachers’ final scores. The additional prediction layers exist only during training. The original teacher supplies acoustic scores before any spelling fallback. A later completed spelling never gives the student advance notice of an earlier word. Even perfect imitation of these scores would leave out part of Original’s 500 ms behavior.

All five experiments started independently from the same [Earlybird speech weights](EARLYBIRD_LOCAL.md) and identically initialized 256-wide classifier. Each trained the classifier for four passes, then jointly updated all six transformer blocks and the classifier for two more. The audio input layers stayed fixed. Epochs four and six give two checkpoints per experiment. Each pass used the same 1,679 batches in a seeded order shared by all five variants. The times above sum the training steps per stage, excluding setup and transfers. The experiment used one seed, 71209.

## How we chose

1. **Train on 30,768 clips** with 8,268 labeled occurrences. The Mac generated both sets of teacher outputs and the Earlybird inputs. An isolated GPU worker fit the five classifiers and speech networks.
2. **Choose on 9,196 separate clips** with 764 target words. For each of the ten checkpoints, compare 360 combinations of preview, score, smoothing, class penalty, ending rule and alert budget. The [ranking](../detection/nemotune/calibration.py) rewards timely and complete mutes, then charges for wholly audible words, leaked audio, extra silence and unmatched alerts. It applies separate limits to ordinary and similar-sounding clean speech. The stricter budget is a sensitivity check.
3. **Freeze decisions before replaying the 10,610 test clips.** Keep one primary choice at each preview. Retain the other arms and the stricter choices to understand what changed. These comparisons use 938 familiar words. Those words have supported earlier experiments, so an independent check matters.
4. **Replay the finalists on separate speech.** Use 22 podcast targets from independent groups, 77 exploratory targets, 41 interview targets, clean controls and 8.92 hours of unbroken conversation. Vary clip starts and keep previous speech across ordered excerpts. Never count repeated versions of a word as new evidence.

A timely mute can allow the first phoneme through. A matched edit must then cover the rest of the word. With no known first-phoneme boundary, the entire word must be covered. On the original research clock we require at least 95% of each previous leader’s timely catches **and** no increase in either clean alert count. Those floors are 149, 572 and 704 catches at 100, 250 and 500 ms. The [phone comparison](PHONE_VALIDATION.md#the-phone-and-the-research-clocks) separately models foreground playback after the file has been scanned.

## Which settings entered the test?

The local selection file `artifacts/detection/student/selection.json` was locked before test inference. These are **development** numbers, with 764 target words. The two alert columns come from different groups of clean clips. Each row uses the highest-ranked rule at that preview.

| Preview | Teacher | Speech layers | In time | Untouched | Ordinary | Similar |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 100 ms | None | Frozen | 168 | 319 | 14 | 2 |
| 250 ms | Tuned | Updated | 525 | 193 | 16 | 6 |
| 500 ms | Original | Frozen | 589 | 162 | 13 | 7 |

The 100 ms choice came from the labels-only control. The 250 and 500 ms choices used a single teacher each. Neither combined approach was selected. Only the 250 ms choice needed the last two passes of speech-layer updates.

### What would the phone have to store?

| Packaging | Size | What it includes |
| --- | ---: | --- |
| One standalone setting | 26.3 MB | A complete speech network and classifier |
| Three independent exports | 78.9 MB | Three copies of the input layers and two copies of the frozen speech network |
| Shared weights | 55.8 MB | One set of inputs, two speech networks and three classifiers |
| [Local package and reader](PHONE_REPLAY.md#e02-stages) | 48.4 MB | The shared arrays, all rules and the class map, compressed losslessly |

The [three standalone settings](../models/detection/earlybird-e02/detector.json) reproduce the saved score and decision paths on 24 development examples with 4,272 model updates each. The [archive reader](../scripts/compact_profiles.py) reconstructs the weight files byte for byte. The two frozen settings can reuse their entire speech encoder. The 250 ms setting requires a second encoder if users can switch among all three. Only the selected model runs during playback. No Nemotron model is needed at inference.

These are decimal megabytes of model assets. Playback buffers, intermediate activations, runtime overhead and battery consumption require a device measurement. The archive contains research weights and settings. The iPhone app has no Earlybird runtime yet.

### How fast did the model run?

On 91 clips totaling 431.42 seconds, the Mac processed 4.3×, 4.6× and 4.5× real time at 100, 250 and 500 ms respectively, excluding intentional pauses. The earlier 24.3 MB Earlybird processed 16.7× with an 80 ms update interval. The newer model works every 20 ms. At 500 ms, 99% of its updates finished within 7.28 ms, but 16 of 25,216 took longer than the 20 ms input interval. The [timing table](PHONE_VALIDATION.md#incremental-compact-detector-on-the-mac) separates the processing cost from playback lookahead.

All 81 alerts at 500 ms and all 80 at 250 ms agreed between single-stream and batch inference. At 100 ms one of 64 alerts moved earlier by one 20 ms update. A repeat of the affected set reproduced the difference. The [comparison](PHONE_VALIDATION.md#which-options-run-on-the-phone) explains why the total counts stayed the same. These are measurements of the Mac implementation only.

## Compute and verification

The private Modal run ran sequentially on one NVIDIA H200. The H100 request received an [automatic GPU upgrade](https://modal.com/docs/guide/gpu). The training payload was 13.01 GB across 366 files. Upload and verification took 14 minutes 57 seconds.

| Worker measurement | Value |
| --- | ---: |
| Check inputs and prepare shared features | 147.2 s |
| Training, all five variants | 955.9 s |
| Worker time including checkpoints | 1,118.3 s |
| Training batches across 30 passes | 50,370 |
| Peak PyTorch GPU allocation | 43.78 GB |
| Returned weight files | 15 files · 147.43 MB |

**Estimated worker compute was $1.39–$1.43 before credits.** This multiplies 1,118.3 seconds by the listed H100 rate plus the configured range of two to three CPU cores and 12 to 20 GiB of RAM. [Modal prices](https://modal.com/pricing) give $0.001192 per GPU-second, $0.0000131 per CPU core-second and $0.00000222 per GiB-second for this estimate. Actual charges can depend on metering, startup, storage and transfers. The estimate excludes time spent on this Mac.

The worker checked 121 training shards and verified that changing later inputs left earlier outputs identical. Mean cosine similarity with the Mac’s reference was 0.999971 in FP32 and 0.999853 in BF16. All six speech blocks changed during joint tuning in each run. On the Mac, the ten PyTorch classifiers agreed with both batched and incremental MLX inference to within 0.000018 on a 96-step training fixture. These checks establish implementation consistency. Detection quality has to be measured on separate audio.

The private upload contained training features, timing and class arrays, teacher outputs, model weights and the worker code. Features can retain speech information. All original audio, transcripts, development and test recordings stayed on the Mac. The temporary volume was removed after matching all 383 staged files to local inputs and outputs. The temporary CLI profile was removed as well. Downloaded recordings, training caches, checkpoints, receipts and results remain local.

[Code for the worker](../detection/student/fit.py) · [Scoring code](../detection/student/evaluate.py) · [Verification steps](PHONE_REPLAY.md#e02-stages)

The research Mac keeps the model receipt, training record and classifier checks under `artifacts/detection/student/` in `run.json`, `run-436dc08869164c/worker.json` and `head-checks/checks.json`.
