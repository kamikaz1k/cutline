# Does fine-tuning Nemotron catch words earlier?

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

28 December 2026 · [Phone comparison](LOCAL_DEMOS.md#tuned-nemotron) · [Progress and results](LOCAL_DEMOS.md#dashboard) · [Local listening instructions](NEMOTRON_FINETUNE_REPLAY.md#inspect-selected-disagreements-locally) · [All measurements](NEMOTRON_FINETUNE_TABLES.md) · [Reproduce](NEMOTRON_FINETUNE_REPLAY.md)

**Keep the existing detectors as defaults and hold off on distillation.** Updating the speech encoder helped at all three delays relative to freezing it. The main experiment fell short of the previous best at all three. The closest result used a second preset chosen on development data. It covered seven fewer words on time at 250 ms, fully muted 108 more, left 48 fewer completely audible and reduced false alerts in both groups on the isolated clips.

A follow-up change to the editor moved that seven-word deficit to an eight-word lead. That lead did not hold in a smaller uninterrupted replay. The 250 ms candidate merits listening tests on new episodes because it often mutes the entire word.

## Same 938 words, same original playback rules

On time requires a correct-class alert and silence from the end of the first phoneme through the end of the target. Full covers the entire word. Completely audible counts targets with no overlapping mute. The delay is the audio waiting to play. Each detector receives only audio that has arrived by its decision tick.

| Delay | System | On time | Full | Completely audible | Ordinary / similar alerts | Extra alerts on target clips |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 100 ms | Adaptive Earlybird | 94 | 1 | 500 | 26 / 9 | 11 |
| | Frozen Nemotron + new head | 54 | 0 | 399 | 22 / 10 | 9 |
| | **Tuned primary** | **76** | **0** | **361** | **23 / 9** | **10** |
| 250 ms | Direct second head | 589 | 122 | 293 | 31 / 15 | 18 |
| | Frozen Nemotron + new head | 497 | 134 | 267 | 19 / 9 | 13 |
| | **Tuned primary** | **539** | **184** | **268** | **14 / 8** | **17** |
| | Tuned, previous matched limits | 582 | 230 | 245 | 22 / 8 | 16 |
| 500 ms | Staged Nemotron | 739 | 721 | 101 | 26 / 13 | 20 |
| | Frozen Nemotron + new head | 641 | 591 | 260 | 12 / 8 | 12 |
| | **Tuned primary** | **680** | **645** | **225** | **10 / 9** | **11** |

The [protocol](NEMOTRON_FINETUNE_PROTOCOL.md) specified the previous winner for each delay and the primary rule before the new scores were available. We counted alerts before merging on 10.36 hours of ordinary speech and 1.88 hours of separate soundalike controls. Neither count may exceed the corresponding prior result. This is a check on the observed sample. It cannot establish equal or lower population rates.

At **100 ms**, the primary model left 139 fewer targets completely audible but covered 18 fewer on time. It never matched 335 occurrences. Of the 524 late starts, 475 were already too late at the decision tick even with instantaneous inference. The less restrictive preset reached 119 on time but triggered 34 / 13 false alerts. It fails the requirement. An earlier acoustic decision is needed.

At **250 ms**, tuning gained 42 on-time words against the primary frozen control. Under the previous matched limits it gained 52, from 530 to 582, with false alerts down from 28 / 12 to 22 / 8. The two models had the same classifier architecture, clip batches, starting classifier and optimizer state. Each selected its rule independently on development recordings.

The matched preset had **141 new full-word mutes and 33 lost** compared with Direct. The net gain of 108 has a paired 95% interval of +8.97 to +14.39 percentage points. Of those 141 improvements, Direct already covered 107 from the end of the first sound onward and left 24 entirely audible. This explains how full mutes could improve while the more forgiving on-time count fell by seven. The percentages describe these automatically aligned recordings. An earlier mute can also cut nearby clean speech.

At **500 ms**, staged Nemotron remains the better choice for coverage. It missed 61 words entirely by class, compared with 225 for the tuned primary. The more permissive tuned preset reached 718 but triggered one extra ordinary alert. Keeping text confirmation available when playback allows it is worth testing.

## How much of the 250 ms difference is in the player?

Every 80 ms the model makes a new decision. The original player waits for the next 20 ms edit boundary after charging processing, backlog and a 20 ms safety margin. A 250 ms playback delay puts this decision near a rounding threshold. A 10 ms service time can reach 220 ms behind the decision tick. A 13 ms service time reaches only 200 ms behind the tick. Allowing an edit halfway through the output block recovers 10 of those 20 ms. The safety margin, classifier, alert times and speech input are unchanged.

| 250 ms comparison | Direct | Tuned matched | Difference |
| --- | ---: | ---: | ---: |
| Original 20 ms mute starts | 589 | 582 | −7 |
| Finer 10 ms mute starts | 589 | 597 | +8 |
| Fixed 8 ms service, original 20 ms mute starts | 589 | 612 | +23 |
| Full words muted, finer grid | 122 | 230 | +108 |
| Completely audible, finer grid | 293 | 245 | −48 |
| Seconds of clean controls muted, finer grid | 20.52 | 13.06 | −7.46 |
| Seconds audible beyond the first sound, finer grid | 69.98 | 59.62 | −10.36 |

The original clip comparison charges each new detector the prior FP16 Nemotron processing trace plus 1 ms for its classifier. This works out to a median 13.46 ms per 80 ms update. The original competitors retain their own replay costs. The 8 ms row is a hypothetical equal-cost scenario. The 10 ms edit experiment followed inspection of the main results. The same change was tested on all 18 earlier configurations and seven feature experiments. Direct remained the strongest qualifying 250 ms reference.

The 597 vs 589 comparison gained 113 on-time words and lost 105. Its paired 95% interval is **−6.16 to +6.73 percentage points**, resampling 34 linked speaker and recording groups. The gain depends on the class mix. For example, the SH class gained 15 words. Without that class the net change is −7. The frozen version covered 552 words with the finer grid, giving a clearer gain of 45 from tuning, with an interval of +2.33 to +7.13 points.

The two detectors also make different mistakes. The matched preset introduced alerts on 20 previously unflagged ordinary clips and removed them from 29. For similar-sounding speech, three clips gained alerts and nine lost them. The paired 95% interval permits up to 0.33 more ordinary false alerts per hour even though the observed count dropped. Inspect representative disagreements in the [local 250 ms review](NEMOTRON_FINETUNE_REPLAY.md#inspect-selected-disagreements-locally). Its 12 cases were selected to expose tradeoffs, so their frequency has no statistical meaning.

## What happened during continuous playback?

The Mac processed 236 excerpts in a single 19.29-minute stream without resetting context between clips. Its 116 targets come from the original test set. There are 60 ordinary and 60 soundalike excerpts. Each cell shows previous best → tuned on the original 20 ms edit grid. Here, unmatched alerts are grouped by the excerpt containing the input tick. Control duration counts the actual muted audio within clean excerpts, including any spillover.

| Delay and preset | On time | Full | Completely audible | Ordinary / similar | Clean seconds muted |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 ms primary | 4 → 7 | 0 → 0 | 76 → 65 | 1 / 1 → 1 / 2 | 0.94 → 0.88 |
| 250 ms primary | 59 → 53 | 13 → 16 | 42 → 44 | 1 / 1 → 2 / 1 | 1.20 → 1.50 |
| 250 ms matched | 59 → 54 | 13 → 19 | 42 → 45 | 1 / 1 → 2 / 1 | 1.20 → 1.54 |
| 500 ms primary | 83 → 67 | 79 → 66 | 12 → 41 | 3 / 0 → 2 / 1 | 3.28 → 2.68 |

At least one control count rose by one for each primary preset on this small stream. It is too small to estimate the true false-alert rate. Even the finer editor left the 250 ms matched detector at 54 on time, behind the 59–62 possible for Direct. The exact finer-grid Direct count is unavailable because that earlier run saved its edits and omitted individual CPU times. The [tables](NEMOTRON_FINETUNE_TABLES.md#same-uninterrupted-excerpts-with-10-ms-starts) explain the bounds.

The 250 and 500 ms checkpoint took a median **19.18 ms per 80 ms update**, with 52.56 ms at p95 and 104.67 ms at p99. Mean processing occupied 31% of the arrival interval, yet 271 of 14,504 updates took over 80 ms. Including the queue, 222 updates took over 250 ms and the worst took 2.51 seconds. The Mac was under load. These are compute measurements with a simulated serial queue. The prior systems ran separately. No phone inference or audio-device latency was measured.

We also applied the same busy Mac timing windows to both detectors on the 938 isolated words. With 10 ms edits, this simulation averages 565.4 on time for the matched detector and 528.7 for Direct. The matched estimate drops from 597 under the original timing assumption. Direct ordinarily runs faster and scored 589 with its own trace. This check isolates the cost of processing. The practical decision should use each system's measured runtime in the intended player.

**For the next test**, keep Adaptive Earlybird at 100 ms, Direct at 250 ms and staged Nemotron at 500 ms. Compare Direct with the matched tuned detector at 250 ms on new continuously recorded episodes with checked boundaries. Track both audible profanity and intrusive edits on clean speech. The [phone comparison](LOCAL_DEMOS.md#tuned-nemotron) uses the 51-second mix and original edit grid. Choose 250 ms and Previous matched, then switch between Prior and Tuned. The separate [local review](NEMOTRON_FINETUNE_REPLAY.md#inspect-selected-disagreements-locally) includes both edit grids.

## What changed in the model

A single Modal run trained a 1,543,226-parameter causal classifier on [Nemotron 3.5 Streaming ASR 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b). Both branches shared five classifier-only epochs. The control continued for seven epochs with frozen speech weights. The other branch restarted at epoch five and updated **604,545,024 pretrained parameters in all 24 FastConformer blocks** for seven epochs. The front-end subsampler stayed frozen and the transcript decoder was bypassed. The trained detector reads layers 12, 16, 20 and 24 and predicts class, onset age, activity and proximity to playback deadlines.

The training set contains 30,768 [NaturalVoices](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h/tree/cf8532b9fa1875eada6af5d76bd39c882c8ed90b) excerpts with 8,268 timed target occurrences. All 2,880 rule and checkpoint evaluations used 9,196 development clips. The [saved selection](NEMOTRON_FINETUNE_REPLAY.md#rescore-the-exact-experiment) chose total epoch 12 for 100 ms and total epoch 8 for 250 and 500 ms. It was sealed before replaying 10,610 test clips. The classifier got no future speech, transcript or reference word times as input.

No clip hashes, recording IDs or known speaker groups overlap between splits. Speaker metadata is missing on 15,276 training clips. The data cover five English classes. The same test set has informed several earlier experiments. Automatic timing labels cover 938 words, and 930 have a first-sound boundary. The remaining eight require full coverage. Thirteen other positive clips have no usable timestamps. A 10 ms difference is small relative to the precision of these labels.

As a causality check, we replaced future PCM after eight synthetic cutoffs at epochs 8 and 12. The local reports are `tuned8-pcm-check.json` and `tuned12-pcm-check.json` in `artifacts/detection/nemotron-finetune/`. All 194 earlier frame comparisons per checkpoint were identical through the subsampler, encoder taps and classifier. A separate run of the streaming WAV command reproduced all five alert times and classes on the 51-second mix. Both editors reproduced the scored cuts sample for sample in the continuous playback audit.

## Cost and retention

The 5.149 GB initial transfer took 573 seconds. The single GPU worker ran for 402.5 seconds. The 2,989 encoder training batches took 294.1 seconds. Peak allocated GPU memory was 24.33 GB. The worker reported an NVIDIA H200. The [app-specific billing report](NEMOTRON_FINETUNE_REPLAY.md#what-the-cloud-run-used) lists $0.48381686 under H100, $0.01066878 for CPU and $0.01082667 for memory. Total metered compute was **$0.50531231** before any credits.

Training inputs, model checkpoints, batch logs, scores and playback traces are retained locally. Raw audio, transcripts, clip identifiers and evaluation data stayed off Modal. The temporary training volume was deleted after verifying all 177 staged files against local copies. The app stopped and the local temporary CLI profile was removed. No native app update, deployment or distillation was performed.
