# What else can a streaming detector learn?

**The first feature I would test for a faster detector is an intermediate Nemotron layer coupled to an explicit first-sound deadline.** Preserve the fast Earlybird path for now. In a new experiment, give the student a target for what a larger model can already hear at that instant, and a separate training target for how that sound eventually resolves. The student must make its decision using the current audio prefix alone.

Numbered notes give [local file paths](LOCAL_DEMOS.md#research-files) for the original research Mac.

## What we actually trained

[NVIDIA’s streaming model](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) is a cache-aware FastConformer recognizer with an RNN transducer. In the [Nemotron runs](DETECTION_RESULTS.md), we froze its speech model and learned separate classifiers using states from layers 16 and 24. The larger staged reference also uses decoder text to catch some words later. The early head, quantized streaming implementation and spelling fallback have different failure modes. In the [Earlybird pilot](EARLYBIRD_LOCAL.md), we adapted the last two encoder blocks and the detector head. The Modal runs here updated classifier weights only.

A large encoder can hear the relevant sound yet make it difficult to recover from its final state. For example, a final layer can be useful for spelling the completed word while an earlier layer exposes the consonant change that distinguishes two prefixes. Freezing the encoder cannot teach it to preserve a discarded cue. Even full fine-tuning optimizes the loss, input clock and distribution we give it. The gradient for getting a transcript right eventually can be very different from the gradient for making a correct irreversible decision by 100 ms at a low false-alert rate. [FastEmit](https://arxiv.org/abs/2010.11148) is an example of directly training for earlier emissions in transducers.

The [Earlybird paper](https://arxiv.org/abs/2611.14421) trains on incomplete speech and forecasts upcoming words. Its timing comparison includes predictions made before a word **ends**. A censor must decide soon enough to erase its **beginning**, or at least the following sound. Our detector uses Earlybird's encoder with a new classification head. Its scores are not the paper's predictive decoder probabilities.

## What the controlled feature comparison tests

[Prior layer analyses](https://arxiv.org/abs/2211.03929) found that feature usefulness depends on layer and task, even when using the same pretrained speech network. To check our own case I trained [seven heads](../detection/recovery/probe_fit.py) with the same 673,192 allocated parameters, 160 hidden units, 12 epochs, input clock, data order, targets and optimizer. A fixed zero gain disables absent input groups. The number of active input weights still differs by configuration. In the direct 16 versus 24 comparison each receives exactly 1,024 active channels.

The study uses the original frozen Nemotron feature cache. Activations were previously quantized per frame and layer. They are normalized on training only, then compressed to signed bytes with 20 units per standard deviation. I checked the downloaded input masks and the scale of the cached development inputs. The median channel standard deviations were 20.08 for both layers on a regular subsample. This comparison does not isolate model depth from how well each layer survives the original activation compression.

Two-layer probes can additionally use 40 Earlybird score margins and/or 112 local sound measurements. For training, the 40 scores always come from a head that excluded that clip's training fold. The reference at evaluation uses the adapted Earlybird head. This is a source of distribution shift. Each probe has its own development threshold. Evaluation uses one fixed 240 ms hold and 8 ms service allowance for all of them. The single-layer probes receive no Earlybird signals, transcripts or adaptively chosen endpoints. Using both encoders in production would need a separate timing test.

At 250 ms on **development**, layer 16 covered 528 of 764 targets, layer 24 covered 114, their combination covered 515 and adding Earlybird scores to the pair covered 551. Each gave 20 ordinary false alerts. The corresponding similar-sounding counts were 8, 3, 3 and 9. The [separate test table](EARLYBIRD_RECOVERY_TABLES.md#separate-feature-experiment) reports all seven choices, including failures to carry the alert limits to test. Treat differences of a few words as exploratory given a single initialization.

## What limits us at 100 ms?

- **Evidence arrival.** At the last useful update for the first-sound rule, [209 of 930 aligned examples](EARLYBIRD_LOCAL.md) had no samples past that sound at a 100 ms delay. The median was 30 ms. At 250 ms it was 170 ms. Two utterances with an identical observed prefix force the same detector output up to that point. Earlier guesses shift the error between false mutes and misses. This is a constraint on this clock and distribution, not a universal ceiling on recall.
- **Update timing.** A fast classifier that runs every 80 ms can still wait almost 80 ms for its next input. A 20 ms playback guard and a 20 ms edit grid consume further budget. Running the frozen classifier at arbitrary new clock rates was already [tested locally](EARLYBIRD_LOCAL.md). A new 20 ms front end needs training on that clock.
- **Text availability.** The [local phrase audit](LATENCY.md#were-the-last-words-visible-in-time) saw the two immediately preceding words as the streaming transcript's exact suffix at only 39 of 683 eligible word onsets. Oracle text from a podcast transcript is a useful offline teacher. It would give the streaming model information the deployed decoder often lacks.
- **The cost of waiting.** [Apple’s progressive detector](https://machinelearning.apple.com/research/progressive-voice-trigger) waits for clearer audio in uncertain cases. A wake word can tolerate a later response. In our use case, waiting can lose the last editable syllable. The recovery experiment includes a separate one-update wait control.

## What survived on test audio

With 8 ms per update at a 250 ms delay, the layer 16 probe covered 605 of 938 words, compared with 130 for layer 24. The two-layer probe covered 604. Adding Earlybird scores to those two layers reached 606, while adding spectral measurements alone reached 564. The full combination reached 562. Their control counts differ. See the [paired layer changes](EARLYBIRD_RECOVERY_AUDIT.md#layer-changes-on-the-same-words). There is strong evidence for reading intermediate layers here. These comparisons give little reason to assume that appending every available measurement is beneficial.

The [recorded-time simulation](EARLYBIRD_FEATURE_COSTS.md) charges the cost of both encoders where applicable. Using just the two Nemotron layers at 250 ms gave 565 on-time words, 222 untouched and 33 / 15 false alerts. Adding Earlybird scores gave 566, 226 and 35 / 9. That one extra on-time word is weak justification for running another speech encoder. The full set of features gave 525, 273 and 26 / 9. Its ordinary alert count met the lower Nemotron limit but its on-time result fell below adaptive Earlybird.

In a [19-minute continuous check](EARLYBIRD_RECOVERY.md#what-happens-without-resets) the two-layer model covered 51 of 116 words at 250 ms, compared with 59 for Adaptive. Both left 44 completely audible. The same two-layer alerts with an idealized 8 ms service time covered 58. On this smaller subset its isolated score was already below Adaptive. This makes the intermediate features a candidate for teaching a faster model, with limited evidence for switching to the large model in a live player.

## Real clean continuations for the next training round

I [ranked](../detection/recovery/hard_negatives.py) the two clocks of excluded-fold predictions on all 23,115 training controls. At each available tick, compare the average of heads 0 and 6 with the average of heads 1 and 7. Take the largest early or middle score over time and both clocks, excluding artificial end padding. Keep 16 clips per training fold, control group and predicted class, with a maximum of two clips per recording in each cell. This procedure uses no test scores as examples. It produced a private review queue[^file-1] of **480 clips from 372 recordings**, equally split between ordinary and extra similar-sounding speech. The two clocks agreed on class and peak position within 160 ms in 431 cases. These are the strongest relative confusions in each cell, not 480 confirmed production false alarms.

The training annotations[^file-2] give some specific contrasts. Each cell contains 48 selected clips. “Should” occurred in 10 ordinary SH candidates, compared with 158 of 17,954 ordinary controls. In the extra near-sound pool, “bit” occurred in 29 of the 48 B candidates, and “focus” and “folks” each occurred in 10 of the 48 F candidates. Word presence anywhere in a clip is insufficient to identify the cause of a score.

For a timing check, [PocketSphinx](../detection/recovery/cue_timing.py) aligned full training transcripts for clips containing candidate words. Count a coincidence when the predicted peak fell 60–320 ms after the clean word started. Check the word under zero or 160 ms of offline padding. Require a full alignment of the supplied tokens and discard any clips with unknown vocabulary.

| Offline alignment | Aligned clips / eligible | Peak near candidate word / usable word-clip pairs | Expected coincidences from a uniformly random available tick |
| --- | ---: | ---: | ---: |
| No padding[^file-3] | 58 / 165 | 49 / 60 | 5.3 |
| 160 ms padding[^file-4] | 71 / 165 | 62 / 72 | 5.8 |

Both passes aligned 38 of the same word-clip pairs. Of those, 31 met the timing criterion twice. This descriptive check selects clips for review. The small and nonrandom aligned subset, hand-picked contrasts and imperfect transcripts make it unsuitable for estimating a population false-alarm rate. No examples were relabeled. A listener should check for missing profanity, crosstalk and bad boundaries before making training changes.

## Experiments in priority order

This was the order for the feature study. See the [current experiment priorities](RESEARCH_IDEAS.md#experiment-priorities) for the project-wide ranking.

1. **Distill a middle-layer teacher on the actual clock.** Compare layer 16, a learned mixture around it and the current 16 + 24 teacher. Distill only scores obtained from the current prefix. Keep a second loss for eventual identity and remaining word duration. Keep both teacher and student on training only, cross-fitting teacher scores if used as inputs. Test the first-sound success rate and completely audible words at unchanged limits. A previous general [soft-label run](EARLYBIRD_LOCAL.md) underperformed the corresponding supervised head, so the supervised control matters.
2. **Train a 20 ms auxiliary head near the decision boundary.** Keep the 80 ms history. At each closed 20 ms frame, predict the likelihood of the next distinguishing phone, onset age and time left until the end. Retain explicit clean continuations of the same initial phone. Compare to an equally sized version trained only on the existing word labels. [Streaming phoneme and grapheme spotting](https://arxiv.org/abs/1710.09617) and [a shared acoustic trigger and verification model](https://machinelearning.apple.com/research/streaming-transformer) motivate these alternatives. Neither establishes an improvement for this task.
3. **Mine real false triggers.** Collect high-scoring negative prefixes from training-only shows using excluded-fold models. Balance by speaker, competing word, length and channel quality. Reserve complete new shows for evaluation. A [synthetic confusable study](https://www.isca-archive.org/interspeech_2025/zhang25h_interspeech.pdf) reports gains on generated negatives. Use that approach to fill scarce pronunciations only after testing real lookalikes. Synthetic-only gains are insufficient evidence for podcasts.
4. **Use disagreement as a confidence signal.** Compare the margin of the best and second-best clean continuations, the 20–80 ms change in score and a teacher's intermediate-to-final disagreement. [Cross-layer keyword spotting](https://arxiv.org/abs/2412.12635) studied a CTC decoder. We would test the analogous signal on frozen states and remove the final layers at inference only if a small student reproduces the improvement.

Choose the primary setting once on development. Test it on unseen shows with manually checked word and first-phoneme boundaries, codec changes, music beds, speaker overlap and multiple clock offsets. Report paired changes by show, class and deadline, including both clean control groups, extra positive-clip edits, residual speech duration and actual processing cost. Predeclare a tolerance and sample-size target before claiming statistical equivalence of false-alert rates. For prerecorded podcasts, measure a separate lookahead mode with permission to inspect future audio.

[^file-1]: Research Mac · `artifacts/detection/earlybird-recovery/training-review.json`
[^file-2]: Research Mac · `artifacts/detection/earlybird-recovery/training-cues.json`
[^file-3]: Research Mac · `artifacts/detection/earlybird-recovery/training-cue-times.json`
[^file-4]: Research Mac · `artifacts/detection/earlybird-recovery/training-cue-times-padded.json`
