# Cutline research ideas

## Experiment priorities

Reviewed 29 Dec 2026. Read from the top down. IDs stay with the ideas as their order changes. This list replaces the proposed sequences in the dated notes below. The [journal](EXPERIMENT_JOURNAL.md) records completed work.

**Which models should we actually use on the phone?** [Phone validation](PHONE_VALIDATION.md) favors Original at 500 ms for coverage and iPhone scan speed. Tuned 20 ms at 500 ms interrupts conversation less often. Choose Tuned at 250 ms for a shorter buffer. At 100 ms coverage is too low to rely on.

**Why this order?** [E02](EARLYBIRD_DISTILL.md) reached 26.3 MB. [E13](DEPTH_RESULTS.md) tested 16, 12, 8 and 6 Nemotron layers. Neither study kept 95% of the earlier catches under both alert limits. Even six full-width layers still cost 98.4 MB. Check whether one phone model can support both [listening priorities](LOCAL_DEMOS.md#dashboard). For compact models, test class-specific cutoffs on Earlybird, then confirm the change on new shows before training another encoder.

| ID | Stage | Experiment | Test | Decision |
| --- | --- | --- | --- | --- |
| E11 | Next on phone | [Can one detector offer both listening modes?](PHONE_VALIDATION.md#catch-more-words-or-have-fewer-interruptions) | At 500 ms, select a quieter rule for Original on development recordings. Compare Original, the quieter rule and Tuned on the same new full episodes. Rate unexpected mutes blind. | Offer two settings on Original only if the quieter one matches Tuned on unwanted cuts and preserves at least as much coverage with no more untouched words. Otherwise keep the two model choices separate. |
| E12 | Next compact test | [Check a separate cutoff for each sound class](EARLYBIRD_DISTILL.md#why-the-half-second-student-fell-behind) | Freeze the speech models. Fit one shared cutoff and a second rule with class-specific adjustments using development data only. Keep a separate calibration split for rare words. | At 500 ms reach at least 704 of 938 without exceeding 26 ordinary or 13 soundalike alerts. Confirm the change on new speakers. The 76-word gap on the S-word motivates the test. |
| E03 | Planned | [Combine early detection with confirmation](PHONE_VALIDATION.md#catch-more-words-or-have-fewer-interruptions) | Of 938 target words, Tuned caught 54 at 500 ms that Original missed under app timing. Check whether a second decision based on one shared encoder can recover them. Include all computation. | Beat 741 on the research clock and 755 on the app clock without increasing either alert count or leaving more words untouched. An overlap count alone cannot establish a gain. |
| E05 | Planned | [Separate profanity from clean soundalikes](EARLYBIRD_FEATURES.md#real-clean-continuations-for-the-next-training-round) | Review the 480 training examples with confusing openings. Compare them with a random sample of clean speech in otherwise identical runs. | Recover more missed words at 250 ms without raising either false-alert count. Break results down by word and speaker. |
| E14 | Candidate architecture | [Can a narrower speech encoder retain useful later features?](DEPTH_RESULTS.md#what-i-would-do-next) | Compare 12 layers at width 384 with 6 at 512. Estimated files are 36.9 and 34.6 MB. Pair each with a labels-only control. Hold the update schedule fixed within each pair and add supervision from later teacher layers. Use development data for selection and a new speaker holdout for confirmation. | Proceed only if the estimated whole file fits 20–40 MB and the student beats Earlybird under both alert limits. The 500 ms milestone stays at 704. |
| E10 | Next encoder | [Compare Moonshine Tiny with Earlybird](RESEARCH_IDEAS.md#experiment-order) | If class-specific cutoffs cannot close the gap, compare a different small speech encoder at the same deadlines with the same editor, training budget and speaker splits. | Switch encoders only for better coverage at the same alert limits or lower measured cost at equivalent coverage. |
| E07 | Device validation | [Measure full-episode cost on iPhone](../podcasts/Tuned.md#on-the-iphone-17-pro) | Compare both deployed Nemotrons on the same full episode. Measure speed, peak memory, energy, heat, seeks and background handoff. Add a compact finalist when it qualifies. | Require uninterrupted playback and measure cost at matched coverage. File size alone cannot establish battery life or usable speed. |
| E09 | Later | [Use extra preview for recorded podcasts](../podcasts/Comparison.md#trying-shorter-edits) | Compare Apple Speech, Nemotron and a second pass that refines boundaries with 2–3 seconds of preview. Keep this separate from live deadlines. | Cover more complete words or remove less clean speech at equal coverage. Measure startup time and interruptions after seeks. |
| E06 | Planned | [Shorten cuts without exposing endings](EARLYBIRD_LOCAL.md#what-comes-through-the-speaker) | Replay identical alerts with fixed, extendable and learned endings. Compare edits blind, before showing the transcript. | Remove less surrounding speech while preserving timely coverage. Check whether listeners can still identify the word. |
| E04 | Planned | [Make 100 ms less sensitive to timing](CADENCE20_TABLES.md#shift-the-waveform) | Randomize training starts within each 80 ms cycle. Compare a 20 ms onset predictor separately, holding the speech history fixed. | Improve on 106 words caught at all four offsets. Check false alerts at every offset and on continuous audio. |
| E08 | Initial check complete | [Test whether earlier speech helps](PHONE_VALIDATION.md#can-preceding-speech-alone-explain-a-change) | At 500 ms, keeping earlier speech added one original Nemotron catch on the independent clips and five on the exploratory clips with equal end boundaries. Earlybird had no change. Separate acoustic warm-up, gating and transcript history next. | Require more timely catches without extra clean interruptions on independent speakers. Count any guesses before word onset separately. |

## Compact model targets

Benchmark used for E02, E13 and future small detectors. Multiply each leader’s on-time count by **95%** and round up to set the student’s minimum. These [clip results](CADENCE20_TABLES.md#10-ms-edit-grid) use the same 938 targets, allow the first sound through, place cuts every 10 ms and reserve 20 ms for playback safety.

| Lookahead | Reference | On time | Student minimum | Ordinary max | Soundalike max |
| --- | --- | ---: | ---: | ---: | ---: |
| 100 ms | Tuned Nemotron | 156 | 149 | 24 | 4 |
| 250 ms | Tuned Nemotron | 602 | 572 | 21 | 5 |
| 500 ms | Staged Nemotron | 741 | 704 | 26 | 13 |

The [24.3 MB Earlybird variant](PHONE_VALIDATION.md#playback-tradeoffs-on-those-same-words) with the second direct classifier (`direct-matched`) reached 663 at 500 ms with 26 ordinary and 12 soundalike alerts. It needs **41 more** to reach 704 and 78 to tie the leader. It left 266 words entirely audible versus 101 for staged Nemotron. The [earlier 5.5 MB student](DETECTION_RESULTS.md#small-models-on-held-out-speech) lost substantial accuracy. A [previous soft-label experiment](EARLYBIRD_LOCAL.md#what-ran-on-the-mac) also missed its baseline. In [E02](EARLYBIRD_DISTILL.md), the 500 ms student reached 648 with 19 ordinary and eight soundalike alerts. The 250 and 100 ms students exceeded their soundalike ceilings. [E13](DEPTH_RESULTS.md) reached 587 at 500 ms with its stricter 12-layer pick and 531 with the smallest 98.4 MB package on its primary setting. The primary 100 and 250 ms settings exceeded at least one ceiling at every depth.

## How to decide

- **Hold the earlier choices fixed.** Keep both Earlybird baselines for follow-up tests and use the full-size leaders for the official targets. Start any class-specific calibration on development speech. Never choose a cutoff from the test differences that suggested it.
- **Avoid reusing the answer.** Split whole shows and speakers into development, teacher comparison and untouched final evaluation. Fit thresholds on development only. Use separate, manually checked speech for final confirmation. Keep all copies of a recording together when comparing timing offsets.
- **Keep the limits separate.** The table’s counts apply only to the original control sets. On new audio compare paired false alerts per hour for ordinary speech and soundalikes separately against the frozen reference. Report uncertainty by show, full mutes, completely audible misses, unrelated cuts, milliseconds lost around each word and processing delay. A small clip lead alone cannot establish a win.
- **Keep the list current.** Move an entry when evidence changes its priority. Mark it Running only after launch. On completion, add its ID, outcome, retained results and decision to the [journal](EXPERIMENT_JOURNAL.md), move it out of the open list and record any follow-up with a new ID. Update the review date and refresh the phone view as described in the [project guide](../README.md#updating-the-experiment-list).

## Prior decisions

- **Completed** · [E13 Nemotron depth sweep](DEPTH_RESULTS.md), [E01 phone validation](PHONE_VALIDATION.md), [E02 distillation](EARLYBIRD_DISTILL.md), [MatchboxNet](MATCHBOX_RESULTS.md), [compression and the small student](DETECTION_RESULTS.md), [adaptive Earlybird](EARLYBIRD_LOCAL.md), [the second classifier](EARLYBIRD_RECOVERY.md), [full Nemotron tuning](NEMOTRON_FINETUNE.md), [20 ms decisions and offsets](CADENCE20.md) and the [spelling audit](../podcasts/Tuned.md#which-check-triggered-each-timely-edit). These supply comparisons for the open experiments.
- **Separate release decision** · The [Hugging Face draft](HUGGING_FACE.md) remains private. Its review is independent of model selection.

The following entries preserve the reasoning at the time of each study.

## 2026-12-28 · After checking speech every 20 ms

The [20 ms study](CADENCE20.md) improved the 100 ms count from 102 to 156. The 250 ms lead was only five, with 29 additional seconds of muting outside marked words. The staged system remains ahead at 500 ms. The next experiment should test whether the improvement survives real speech timing. Pause distillation until the teacher actually wins on unfamiliar shows.

The [offset study](CADENCE20_TABLES.md#shift-the-waveform) found that only 106 of the 156 successes repeated at all four input alignments. At +60 ms the 100 ms preset made 27 ordinary false alerts against the original limit of 26 and [Earlybird’s 22 on the same input](CADENCE20_TABLES.md#earlybird-on-the-same-shifted-clips). At the other three starts both kinds of false alert fell against Earlybird. The stricter preset met both ceilings across all offsets and added ordinary errors on the uninterrupted replay. Set separate development limits for the worst offset and for continuous audio before selecting any new rule.

1. **Use a new continuous evaluation.** Freeze the rapid 100 ms model against adaptive Earlybird. At 250 ms retain Direct, the first tuned matched preset and the rapid primary setting. At 500 ms keep staged Nemotron with text. Reserve entire unseen shows and speakers. Randomize the input phase independently of annotations. Mark word starts, first sounds and ends by ear on a finer time base. Count ordinary and similar false alerts separately, plus false speech removed per hour. Report clean clips where the systems make different mistakes. Keep all final episodes out of threshold selection.
2. **Judge the edit as a listener.** Randomize the order of two edits and hide the transcript and system names. First measure whether a listener can identify the target without a cue. Then compare intrusiveness and damage to surrounding speech. Reserve separate listeners or excerpts for each first impression. The private eight-clip comparison is deliberately balanced for demonstration and unsuitable for estimating rates.
3. **Train for varied timing and early confusions.** In a future authorized run, compare the same rapid model with and without start offsets sampled independently on every training view. Keep validation offsets balanced and include offsets smaller than one detector tick. Separately remove the learned adjustment for position within the 80 ms cycle to isolate that feature. Use the existing 480 training-only confusions. Target the first few sounds where “damn” overlaps clean alternatives. Inspect per-class and per-speaker changes. Do not use the newly observed test mistakes as training labels. At 100 ms, instant processing alone could rescue only 17 additional words on the primary grid.
4. **Measure sustained performance separately.** The Mac averaged 10.31 ms per 20 ms block, yet one burst built up 820 ms of delay. Time capture through release on the actual hardware under load. Compare a bounded fallback for overdue decisions with the existing queue. Keep the same safety margin. Avoid promising live 100 ms playback from average processing time.

## 2026-12-28 · After updating the full Nemotron speech encoder

The [encoder experiment](NEMOTRON_FINETUNE.md) found that updating all 24 speech blocks helped relative to a frozen encoder. The primary settings stayed inside both false-alert limits at all three delays and fell short on first-sound coverage. The 250 ms matched preset is worth a serious listening test. On the original edit grid it fully muted 230 words against 122 and left 245 completely audible against 293, while trailing 582 to 589 on first-sound coverage. Changing mute starts alone to 10 ms moved the comparison to 597 against 589. The paired interval spans zero.

1. **Validate the 250 ms result before distillation.** Freeze both 250 ms detectors, including the tuned matched preset, and evaluate the original and finer editors on new uninterrupted episodes. Hold the lookahead, safety margin and CPU schedule constant. Have listeners independently label audible profanity and intrusive clean edits. The [diagnostic excerpts described in the replay guide](NEMOTRON_FINETUNE_REPLAY.md#inspect-selected-disagreements-locally) illustrate the changes. Reserve new episodes for the decision.
2. **Measure the deadline in the actual player.** Record arrival, queue, decision and audio release timestamps. The estimated median was 13.46 ms per update. Under load the Mac measured 19.18 ms, with 222 queued updates exceeding 250 ms. The matched preset trailed Direct 54 to 59 on the same 116 words in one stream and triggered one additional ordinary alert. Run both on the same hardware under comparable load, with the same input rhythm.
3. **Give 100 ms an earlier signal.** On 475 of 938 targets, the primary matched alert is already too late even with zero processing time. Try an onset model using 20 ms of fresh audio per update and the last available 80 ms Nemotron state. Test alignment offsets separately and keep the same control counts. A higher cadence cannot recover the other 335 words with no matched alert by speeding up identical decisions alone.
4. **Keep the staged 500 ms comparison.** Its full decoder and acoustic path missed 61 matches against 225 for the tuned primary. Any proposed confirmation path should be evaluated on the joined output, counting false alerts before merging edits. No extra training is scheduled.

## 2026-12-28 · After the Modal recovery experiment

The [main verifier](EARLYBIRD_RECOVERY.md) gained 35 first-sound passes at 250 ms and reduced both control counts. It muted at least part of 32 previously untouched words but let 32 others escape entirely. The simpler direct head at adaptive limits gained 38 passes and reduced fully audible misses by six. Keep both as frozen references. The [two-layer Nemotron probe](EARLYBIRD_FEATURE_COSTS.md) reduced untouched words by 77 in the recorded-time simulation. Its on-time improvement is less certain.

1. **Prioritize the 250 ms tradeoff.** Compare the direct head with a student receiving current-prefix supervision from Nemotron layers 16 and 24. Leave the student's parameter count, training schedule and feature access unchanged. Evaluate any language context on the actual streaming clock.
2. **Recover the SH class without opening the gate indiscriminately.** The main 250 ms rule reduced fully audible F-word forms by 21 but left 20 additional SH words fully audible. Review the [real training confusions](EARLYBIRD_FEATURES.md#real-clean-continuations-for-the-next-training-round) before using them in balanced contrastive training. Include ordinary controls, similar continuations and a matched random sample.
3. **Treat 100 ms as a separate timing problem.** Train an inexpensive first-phone and onset head on a 20 ms clock. Keep the 80 ms history and test at four offsets. Measure untouched words, first-sound coverage, matching alerts, clean interruptions and time lost to stray edits. Confirm on fresh episodes with manually checked boundaries. Do not pick between these variants on the existing 938 words.

The [replay commands](EARLYBIRD_RECOVERY_REPLAY.md) and [Modal timings](EARLYBIRD_MODAL.md) are saved. No new training is scheduled.

## 2026-12-28 · What to try after the local Earlybird pilot

**Primary question for the next run.** Can a second decision using the same small speech model recover untouched words while retaining the early passes? The [local results](EARLYBIRD_LOCAL.md) show a 145-word advantage over Nemotron at 250 ms under the first-sound rule, but 118 extra words were left untouched. At 500 ms even perfect timing on every matching alert from the selected gate would reach just 656 words. The reference already covered 739. Start with the recovery experiment below. Keep the 80 ms input step.

### Prepare a recovery classifier

The [candidate study](EARLYBIRD_LOCAL_TABLES.md#can-weak-predictions-help-recover-misses) puts a number on this opportunity. At 250 ms, the primary detector left 161 of 764 development words untouched vs 121 for Nemotron. At up to one extra candidate per ordinary minute, a perfect verifier taking 20 ms could still cover 78 of the 161 after the first sound. Waiting a full 80 ms update reduces that ceiling to 44. At 500 ms, the same 20 ms setting could cover up to 89 of 147 untouched words vs a 74-word gap to Nemotron. Those are individual opportunities, some of which may conflict. Recovering 40 at 250 ms would close the development gap in fully audible words if no other words got worse. Lowering the threshold alone allowed 251 ordinary false alerts. Start with a verifier on the existing tick, compare with waiting one tick, and reserve room for its errors when calibrating the primary detector.

The [partition builder](../detection/bird_folds.py) saved three training folds in `artifacts/detection/earlybird-pilot/recovery-folds.json` from the original 30,768 training examples. The large connected recording group spans 465 recordings and 11,569 clips. Keep it intact. Three folds give comparable quantities of speech and 34, 34 and 35 examples of the rarest word. Group diversity varies sharply. Report results by fold as well as overall.

| Fold excluded from fitting | Fit clips | Clips to predict | Hours to predict | Linked groups | Timed words |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 19,175 | 11,593 | 12.97 | 5 | 2,475 |
| 1 | 21,192 | 9,576 | 11.13 | 309 | 2,897 |
| 2 | 21,169 | 9,599 | 11.14 | 315 | 2,896 |

1. Fit three independent copies starting from the original pretrained speech model. Each copy sees two folds and makes predictions on the excluded one. Keep the whole excluded fold out of feature normalization, fitting, teacher labels and rule selection. Weights learned on the full training set would contaminate these predictions. Frozen features from the unadapted public model are reusable. Some training recordings have no known speaker identity, so this can only enforce known links.
2. For each excluded clip, collect the early decision history, the late acoustic evidence and any missed or partially muted targets. Retain false triggers, similar clean continuations and a random ordinary sample for calibration. Train a small second classifier to use this evidence when the primary detector remained silent. Keep its history causal and share the original speech features. Compare against the same number of extra parameters and training steps spent on the original classifier alone.
3. Calibrate the combined alert stream on development. Count a repeated warning once per class cooldown. Compare both strategies at Nemotron's limits of 20 ordinary and nine similar-sounding development alerts. Preserve the earlier settings as fixed baselines, including the primary Earlybird rule with 20 ordinary and 15 similar-sounding errors. Primary outcomes should include coverage through the end at 250 ms, fully audible words, sound leaking past the first phoneme, ordinary interruptions and 500 ms recovery. Report any tradeoff. Test on fresh shows with new manual boundary checks and repeat at different update phases.
4. Modal is the preferred future training platform. The [portable check](EARLYBIRD_LOCAL_REPLAY.md#verify-the-portable-training-graph-locally) uses generated noise and includes no speech. Start with that check before considering any transfer of training inputs. The [CPU check](EARLYBIRD_LOCAL.md#is-the-training-code-ready-for-a-gpu-comparison) found four different alert sequences across the development set with PyTorch. Validate claims on the target runtime with thresholds locked on development. The completed experiment and data preparation were local.

### Other follow-ups

See the [local results](EARLYBIRD_LOCAL.md), [measurement tables](EARLYBIRD_LOCAL_TABLES.md), [protocol](EARLYBIRD_LOCAL_PROTOCOL.md) and [replay instructions](EARLYBIRD_LOCAL_REPLAY.md). The ideas below started with the fourth classifier on development speech. The fifth run also tuned two speech layers. At 500 ms it left 197 of 764 development words uncovered. Of these, 145 lacked a matching alert, 32 had an early ending, and 20 were late. A duration change alone cannot recover most of the misses.

One timing check is already complete. Sampling the frozen 80 ms rule at four offsets from cached 20 ms scores, 429 of 764 development words passed at 250 ms on all four clocks. Another 160 passed on some clocks. On the 116-word continuous recording the corresponding counts were 44 and 25. This uses a common 8 ms cost and the first-phoneme allowance. Prioritize outcomes for the same word across all offsets over small changes in aggregate coverage. Use genuinely new recordings for the next comparison.

1. **Measure timing on fresh shows.** An identical detector trained with varied update phases reached 509 of 764 words at 250 ms with the first sound allowed. The single-phase version reached 468 at the same ordinary false-alert count. Duplicate each fresh excerpt with 0, 20, 40 and 60 ms of leading silence and compare the worst phase as well as the mean. Group all four copies together when calculating uncertainty. Review uncertain phoneme transitions and endings by ear. A 40 ms annotation error can materially affect a 100 ms claim.
2. **Prioritize missed detections at 500 ms.** The varied-phase head left 221 words uncovered at 500 ms. Of those, 169 had no matching alert, 41 had a cut that ended early, and 11 started too late. For the no-match group, evaluate a second pass on the same stream with a compact recovery classifier trained on held-out predictions from training shows. Include false triggers and clean confusable words from those same training folds. Keep the *combined* false-alert budget unchanged. Check the per-word breakdown before increasing the vocabulary. The training material contains only 103 examples of “asshole” versus 2,866 of “shit.”
3. **Score endpoints separately.** For the same development alerts at 250 ms, an active-word extension raised coverage from 509 to 548. It cost 0.08 extra seconds on 8.14 hours of ordinary controls and 8.66 extra seconds outside targets on timed positive clips. A flat 400 ms hold covered 544 and cost 2.64 and 69.16 extra seconds respectively. Next, use a learned end estimate to take back excess mute time. Reject cuts that leave audible endings. Keep this experiment separate from changing the encoder.
4. **Test preceding speech under controlled ambiguity.** Averaging the scores of several small heads did little for the common 250 ms score. Requiring agreement over recent steps improved one 100 ms setting but reduced common-rule coverage. Compare short acoustic history to a small prior conditioned on a few seconds of earlier words. Use clean continuations of the same initial sounds to expose guessing. Score decisions before onset separately. A guess can start extra computation, but should not silence speech by itself.
5. **Compare Moonshine Tiny only after fixing the timing protocol.** Use the same varied phases, number of training passes, deadlines, decision budget and listener-facing editor. Verify which layers depend on future audio. Keep the previous stock Earlybird recognizer as a separate decoder comparison. A new encoder must earn its extra compute or memory on unseen recordings.

## 2026-12-27 · Can a smaller encoder catch words early and preserve nearby speech?

**Next experiment.** Compare frozen Earlybird and Moonshine Tiny Streaming encoders with the same Cutline classifier. Keep the current 4-bit Nemotron implementation fixed as the reference and potential teacher. Separately, improve edit boundaries on Nemotron so we can measure that gain independently of encoder choice.

### Evidence behind the choice

| Test | Nemotron | Apple Speech |
| --- | --- | --- |
| [Paired Mac replay](../podcasts/Comparison.md#mac-results), 116 targets, 500 ms | 80 fully covered, 79 by a matching alert | 5 fully covered, 4 by a matching alert |
| Same replay, 3 s | 108 fully covered | 113 fully covered |
| [Paced iPhone 17 Pro mix](../podcasts/Comparison.md#iphone-17-pro-verification), 8 targets | 433 ms median alert, 5 fully covered at 500 ms | 893 ms median alert, 0 fully covered at 500 ms |
| [Build 5 full player](../podcasts/README.md#build-5-on-iphone-17-pro), 50.97 s mix, 2 s lookahead | 8/8 covered, 20.16 s muted, 4.75 s processing | 8/8 covered, 8.08 s muted, 4.62 s processing |

Nemotron's packed Metal weights occupy about 399 MB. It processes this local mix at 10.7× playback speed. Sustained battery use, memory and thermal behavior remain open questions. The small phone mix verifies operation. Use larger held-out recordings to estimate accuracy. Full-player lookahead measures source audio, while paced replay charges computation against the deadline.

### Proposed architecture

Feed 16 kHz mono audio through one causal streaming encoder. Reuse intermediate features across the following heads and pass their scores to a single decision policy controlling an editable PCM buffer.

- **Recognition.** Start with the existing six-class task and temporal classifier design. Adapt feature projections and layer taps to each encoder. Keep decoder-based recovery separately measurable.
- **Boundaries.** Estimate elapsed time since onset, whether the word is still active and its endpoint. Apply a small calibrated safety margin. Lookahead determines how far back the player can edit. The predicted boundaries determine how much it should mute.
- **Early recognition.** Train separate objectives for 100–160, 250 and 500 ms after onset, with optional recovery at 750–1,000 ms. Calibrate the combined false-alert rate. [Earlier development runs](LATENCY.md) gained early detections at the cost of later recall.
- **Context.** Test whether preceding speech helps adjust the threshold for an ambiguous prefix. Require acoustic evidence before muting. Score forecasts made strictly before onset separately from recognition of unfinished words.

For prerecorded episodes, analyze 2–3 seconds ahead and refine boundaries before playback. For live audio, start with a 250–500 ms editable buffer and measure how much target audio escapes.

### Experiment order

1. **Compare encoders.** Probe [Earlybird](https://arxiv.org/abs/2611.14421) and its [Moonshine](https://github.com/moonshine-ai/moonshine) starting model on the same splits, audio prefixes and training budget. Earlybird's [16.8 MB release](https://huggingface.co/sahilmahendrakar/Earlybird-29M) is the full quantized recognizer. Its predictive advantage may depend on the decoder. Compare encoder-only probes with full decoding before deciding whether to keep the decoder.
2. **Localize edits.** First replay identical Nemotron alerts with different boundary rules. At 3 s, [shortening edits](../podcasts/Comparison.md#trying-shorter-edits) reduced control audio removed from 41.14 to 10.34 s while full coverage fell from 108 to 107 words. Compare learned boundaries against that simpler rule, then transfer to the strongest compact encoder.
3. **Train multiple deadlines.** Compare joint training with the single 500 ms head at the same false-alert budget. Check repeated words, similar sounds and late recoveries.
4. **Test distillation.** Compare labels alone, Nemotron soft targets and partial encoder fine-tuning. The [previous small student](DETECTION_RESULTS.md) trained from scratch. This test starts with pretrained speech features.
5. **Add context only if it helps on unseen shows.** Compare the same acoustic model with and without prior context. Track false cuts on plausible but clean continuations.
6. **Verify on iPhone.** Compare Metal and Core ML where supported. Measure startup, sustained throughput, peak memory, energy, thermal state and playback underruns during a full episode.

### Decision criteria

Choose thresholds on development recordings. Compare at matched false alerts per ordinary clean hour. Report similar-sounding controls separately. Track correct-class full coverage, leaked target milliseconds, excess edited milliseconds and median and P95 onset-to-alert latency. Retain the [938-word podcast evaluation](DETECTION_RESULTS.md) for continuity and reserve unseen shows for final confirmation.

Proposed stretch goals are under 30 MB of deployed weights, median phone alerts under 250 ms, over 85% full coverage at 500 ms and over 97% at 3 s on the paired replay, over 75% less control audio removed than the original 3 s rule, and sustained 10× playback speed. These are targets for future runs.
