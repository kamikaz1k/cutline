# How early could Cutline decide?

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

[Measured 500 ms results](DETECTION_RESULTS.md) · [Streaming detector](DETECTION.md) · [Available context and timing counts](#what-the-evidence-can-support)

Numbered notes give [local file paths](LOCAL_DEMOS.md#research-files) for the original research Mac.

## Three clocks

**History** is audio that already arrived. We can use it without waiting. Each layer of the [streaming encoder](../detection/fast.py) keeps 56 prior key and value positions at 80 ms per position, or 4.48 s per layer. Each layer also caches the last eight convolution inputs. Earlier layers can encode older information in those states. The [direct classifier](../detection/direct.py) uses the current state and six previous steps of its own, or 480 ms of past encoder history. Its two taps come from layers 16 and 24. These overlapping intervals do not add up to a fixed amount of raw audio.

The streaming recognizer also carries recurrent state from its earlier tokens. In the current combined detector a target spelling can recover a missed acoustic alert. The text state does not feed a separate forecast of the next word. The detector resets between independent clips, and keeps its running state within a complete call.

**Time to an alert** runs from the start of a word until the signal is available. Part of this time is the audio needed to distinguish the word, part is waiting for a model update, and part is compute and any queued work. Our first update consumes 20 ms. Later updates arrive 80 ms apart. The measured step cost already includes processing the input. Do not add the same frontend time twice.

**Added playback delay** depends on where the samples come from. An application with a locally decoded podcast can run ahead. A truly live stream can only use samples received so far. If the detector needs 350 ms and the player already provides 300 ms of usable lead, another 50 ms plus any uncovered output overhead would suffice for that alert. This assumes access to those samples before playback and the ability to replace them. An audio device's internal output queue is only useful if it is still editable.

For a word starting at time zero, the complete beginning can still be covered if

```text
time of last required input + compute and backlog + editing margin
    ≤ existing editable lead + added playback delay
```

A decision 320 ms after onset with 100 ms of editable audio can still protect the tail of a long word. Its first 220 ms may already have played. Recovering those samples later is impossible. A positive alert alone also does not identify the exact boundaries to edit.

### If the first sound can pass

The [first-sound replay](DETECTION_FIRST_SOUND.md) moves the latest acceptable start of the edit to the beginning of the second sound. For /f/ the consonant may pass, but the following vowel and the ending must both be hidden. Add the first sound’s duration to the right-hand side of the inequality, then account for rounding to an output block. A 250 ms buffer and a 120 ms first sound give up to **370 ms from onset** to make the edit, including scheduling. Playback is still delayed by 250 ms. The incoming stream may already contain the vowel when the user hears the /f/.

With the original 4-bit Staged + text alerts, 387 of 938 edits met this rule at 250 ms and only 7 at 99 ms. The first boundary comes from an offline estimate. A detector trained for this goal could predict how much audio to replace from recent acoustic evidence, while the player keeps its delay fixed. Use phoneme times as supervision and for checking results. A live detector cannot look up the actual future boundary.

## Where the time went

| Change already tested | Consequence on the Mac |
| --- | --- |
| Verify the earliest valid input block | The first 80 ms encoder update can use 20 ms of input, saving one conservative 80 ms step. Suffix perturbations checked that earlier output did not depend on later PCM. |
| Compare 320 and 80 ms speech updates | 320 ms decoded more audio per second. Spelling decisions in both settings were usually too late to act by 500 ms. Both had about 740 ms median input delay on matched podcast words. |
| Classify hidden speech features directly | Median input delay became 340 ms. At the original sensitivity the direct signal found 824 of 938 by 500 ms, with 8.40 ordinary false alerts per hour. The 80 ms spelling-only detector found 21 by that deadline with 0.19/h. |
| Cache attention projections | P95 warm Direct step time fell from 16.84 to 12.37 ms. Previous keys and values are reused instead of projected again. |
| Smooth adjacent scores and allow a second acoustic check | The first strong signal can act immediately. Staged checks the same hypothesis 240 ms later if needed. Spelling recovery improves later recall. It rarely advances the first signal. |
| Compress weights or train smaller networks | 4-bit encoder weights preserved most of the original timely performance. A separate 5.52 MB distilled network saved milliseconds of computation but missed many more words. |
| Move training labels closer to onset | The original earliest window was ages 3–5 updates. Two exploratory windows beginning at 0 and 1 update are saved with development histories. The shorter deadline study was paused before a held-out comparison. |

The timing and class counts are in the [comparison tables](DETECTION_RESULTS.md). The 340 and 740 ms medians describe different matched populations. A 400 ms difference between medians is not a guarantee for an individual word. The [earlier Matchbox comparison](PODCAST_RESULTS.md) also tested frame placement, required hits and 60 ms of additional context. The longer-context run got more matches but covered fewer complete words.

The two parked training runs illustrate why changing the training objective matters. These are **development** checkpoint scores on the same 764 automatic alignments, with 40 ms reserved and 48 false alerts in 8.14 clean hours (5.90/h) in each row. The models were selected on this sample. No held-out or real-time claim follows from this table.

| Training objective | Best epoch | By 250 ms | By 500 ms |
| --- | ---: | ---: | ---: |
| Original 500 ms[^file-1] | 10 | 7 | 688 |
| Earlier 250 ms[^file-2] | 12 | 273 | 416 |
| Strictly under 100 ms[^file-3] | 8 | 114 | 114 |

The last row managed 31/764 strictly before 100 ms. A training objective that rewards the first sound can move more alerts earlier while sacrificing later detections. These checkpoints are separate from all single-stream 500 ms results.

## How much could faster computation buy?

The 4-bit replay audit[^file-4] explains every one of the **202** Staged + text misses at 500 ms. There were 61 without a matching signal, 130 that consumed more than 500 ms of speech, and 11 that required the input tick exactly at 500 ms. Even an extremely fast processor still needs some positive amount of time after that tick. No alert from before the deadline missed it because of processing or queueing on this run. This is a result about this detector and these timestamps. A slower device can still make a timely alert late.

| When the player needs the signal | Available signals on time / 938 | At most this much target audio still editable |
| --- | ---: | ---: |
| 99 ms | 1 | 24.2% |
| 250 ms | 11 | 57.8% |
| 500 ms | 736 | 83.9% |

The last column[^file-5] assumes exact boundaries, perfect editing and the same correct triggers. It counts a partly exposed word by the duration still available. The actual 500 ms window covered 82.5% of marked time. Of the 112 partial words, 97 started playing before the edit reached them and 15 outlasted the window. The distinction matters if the aim is to prevent anyone from hearing the beginning.

The 500 ms classifier used 260 ms of input for 154 matches, 340 ms for 477 and 420 ms for 94. A faster processor still cannot make those inputs arrive by 250 ms. The weights were explicitly trained to recognize a word that had already begun several steps earlier. The result is not an upper bound on a model trained for earlier evidence.

Compute can matter a lot when the deadline falls just after a decision tick. At **350 ms**, FP16 and 4-bit Staged + text got 644 and 642 by the input clock, but only 165 and 472 after computation. The 340 ms tick leaves just 10 ms to finish, between the observed 9.48 ms and 12.46 ms median step times. Hundreds of words landed on that same tick. The size of this apparent gain depends heavily on the 80 ms alignment grid. It cannot be generalized to arbitrary word phases or deadlines.

For already decoded audio[^file-6], the warm Mac model processed the first 500 ms in 65.8 ms at median and 75.3 ms at P95. Starting after this initial work and permitting up to a second of read-ahead held the required lead for all but two updates in one clip. This measures a possible player schedule using recorded service times. It omits loading the model, fetching and decoding audio, routing and device latency.

On the 34 longer call files[^file-7], the 4-bit model stayed loaded but the first step of a new stream took a median **214 ms**. Of 26 steps over 80 ms across 215,072 updates, 19 were the first step of a file. Analyzing the first 500 ms took a median 269 ms and P95 541 ms. Only four starts finished under 100 ms and 16 within 250 ms. FP16[^file-8] needed a median 798 ms to prefill and no call started under 100 ms. This contrast is a reason to benchmark start, resume and seek separately. This run did not isolate the cause. Treat the podcast startup measurement as a result for many short clips processed in succession.

## What the evidence can support

The podcast audit[^file-9] counts 938 timed targets. Their median duration is **320 ms**. Only 13 end within 100 ms and 315 within 250 ms. A model can often recognize a word before it finishes. A phrase like “what the…” still admits a range of completions, including clean speech. The first fricative in an F-word can also belong to “fun” or “fund.” If two continuations have exactly the same available signal and prior conversation, any causal detector has to give them the same decision. It can wait for distinguishing evidence or accept some mistakes.

On the original annotations, all 938 onsets are on an 80 ms grid. Possible input delays begin at 20, 100, 180 and 260 ms. With a 40 ms compute allowance, only the 20 ms tick qualifies for **under 100 ms**, and the 180 ms tick is the last one within **250 ms**. Even without a compute allowance, exactly 100 ms fails a strict under-100 test. Real words can start anywhere between updates. A faster decision clock can reduce the wait to sample evidence. It cannot supply a sound that has yet to occur.

The Staged + text input histogram has 478 matches at 340 ms and 98 at 420 ms. With a 40 ms allowance the original count by 500 ms is 739. In a sensitivity check, moving every assumed onset 80 ms earlier gives 641 and moving every onset 80 ms later gives 743, holding the original word assignments fixed. Those shifts are hypothetical. Human timestamps and random stream phases would give a better short-deadline test.

False alerts constrain early guesses. At 80 ms per step there are **45,000 updates an hour**. Two wrong interruptions per clean hour would allow roughly one per 22,500 updates on average. Adjacent decisions are correlated and triggers are suppressed during cooldown. This is an event budget, not an independent per-frame error probability. Training and test clips intentionally overrepresent target words. Their observed fraction of positive clips cannot supply a prevalence estimate for ordinary listening.

## How predictive is a phrase?

I checked all **41,910 annotated parts** of the 244 recordings represented in development. This includes ordinary speech outside our deliberately enriched audio sample. Among 463,105 normalized transcript words, 783 (0.17%) were one of the six spellings. After “what the” the fraction was **19/119 (16%)**. A player that censored the next word solely on this cue would make 100 unwanted edits in these annotations.

| Previous words used | Targets with enough history in the part | Same phrase also followed by a non-target in development | Phrase seen before a training target | Of these, seen with the same target class |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 747 | 740 | 693 | 659 |
| 2 | 701 | 578 | 408 | 355 |
| 3 | 627 | 233 | 132 | 119 |
| 4 | 537 | 62 | 34 | 31 |

Each cell counts target **occurrences**. The second numeric column looks for ambiguity retrospectively. The last two use the fixed 8,268 training targets for lookup. Longer exact phrases collide less often and become scarce. For example, a two-word dictionary that prepared an edit whenever the phrase had preceded any training target would have prepared 408 at target positions and **104,385 at other positions**. A four-word dictionary would have prepared 34 and 1,867 respectively.

The phrase audit[^file-10] uses perfect access to the supplied transcript up to the preceding word, including words the live decoder may still be working on. No text is joined across part boundaries. The transcript can contain errors, and the recordings were selected by the project. These counts describe this sample only. They are neither calibrated live probabilities nor limits on a learned language model. No transcript text was copied to the dashboard.

### Were the last words visible in time?

I replayed the streaming decoder[^file-11] on CPU using the existing 8-bit development feature cache from layer 24. For each of the **764** timed target occurrences, I stopped reading its emitted text at the last input tick through onset, including any partially spelled word. I then compared the visible suffix with the preceding words of the same annotated part. Only 553 of the 764 had any visible text yet.

| Length of phrase | Targets with this much preceding text in the reference | Exact suffix visible by onset | Exact suffix visible 80 ms earlier |
| --- | ---: | ---: | ---: |
| One word | 728 | 46 | 39 |
| Two words | 683 | 39 | 33 |
| Three words | 611 | 33 | 27 |

The last visible pair matched the immediate lead-in on **39/683 (5.7%)**. In 321 more cases it matched a pair one to four words behind, and in 323 it matched none of those five locations. In the 18 timed examples following “what the,” that pair was never the exact visible suffix by onset. This check does not time a language predictor. It asks how much of a perfect-transcript cue is actually available.

Some mismatches can reflect spelling, tokenization, partial words, recognition errors or timestamp error. Repeated phrases can also match by chance. This checks the input clock, ignoring computation, so it gives the decoder the benefit of any doubt about compute delay. The restored features are approximate. On 699 clips the cached replay reproduced the original decoder's target classes in 688 and both class and tick in 685. This consistency check covers target alerts only. It does not prove that every other token was identical.

## How to use the preceding conversation

A useful next experiment would let context change how much acoustic evidence is needed. It would keep the first guess internal and require matching sound to trigger an irreversible edit.

1. **Give the most recent speech to the acoustic classifier directly.** Reuse the existing streaming encoder. Let recent hidden features carry unfinished sounds, prosody and emphasis. Use a small recurrent state for older words that the streaming recognizer has already emitted. Include time since the last update so stale text has less influence. Let the state decay over 10–30 seconds, clear it on a seek or recording change, and test resets at speaker changes. Keep only the running state in memory and provide a cold-start path for clips without history.
2. **Predict a class and a time interval.** Add a separate output for the chance of each class starting in the next 100 or 250 ms, including a no-target outcome. Supervise it with future start labels while allowing its inputs to depend only on the past. The existing model learns to identify words that have already started. It needs a different training target to anticipate one. Train and calibrate on continuous speech at natural frequencies. A forecast that a word will occur sometime in the episode provides little help with the current syllable.
3. **Use that forecast as limited evidence.** Train a small fusion layer on past-only signals. Let it adjust each acoustic threshold within a narrow range. Retain a minimum sound-match requirement. The speech representation already includes some context, so simply multiplying classifiers can count the same evidence twice. A forecast can prepare a possible edit in the unplayed queue. Cancel it before playback if the sound disagrees.
4. **Evaluate what context actually buys.** Compare the same weights with history reset, true history, shuffled history from the same recording, and context alone. Compare acoustic-only, language-only and fused scores. Match clean false alarms per hour on development. Freeze the rules before testing. Report first-100-ms and 250-ms recall, the existing 500-ms baseline, false alerts per hour, repeated words, partial versus whole-word coverage, compute and carryover after speaker changes. Keep an independent continuous test set with human-checked onsets. Use the exact emission time of each streaming token, never an offline transcript that already reveals the answer.

If the fast decision must fit under 100 ms, I would try a small acoustic confirmation path on the 10–20 ms audio blocks already arriving between encoder steps. The full model can periodically update the context and check likely words. A speculative edit can be withdrawn only while the affected audio remains in the application buffer. Once a beep starts, a correction cannot undo it. Count canceled internal guesses separately from interruptions a listener would hear. This is a proposal. The current system does not implement that predictor.

Only 150 of the 938 timed targets have 4.48 seconds of previous in-clip audio, just two have ten seconds, and none have thirty. The median preceding audio is 2.08 seconds. This is elapsed audio, which may include silence. Concatenating unrelated excerpts would teach artificial context. The 34 intact calls are useful as a check but contain only 16 target words. Keep test recordings out of training.

In the current 4-bit Staged + text replay, 75/117 targets with less than half a second of history were on time at 500 ms, compared with 258/329 for 0.5–2 seconds, 285/342 for 2–4.48 seconds and 118/150 for longer histories. These are different words, positions, speakers and recordings. They do not measure a gain from retaining context. That comparison would require replaying each word with and without its own preceding audio.

## What related work tells us

- [Unified speculation, detection, and verification keyword spotting](https://www.amazon.science/publications/unified-speculation-detection-and-verification-keyword-spotting) describes early, provisional and later decisions sharing a model. In a player an early guess can prepare an edit while later evidence determines whether to apply it.
- [Latency control for keyword spotting](https://www.isca-archive.org/interspeech_2022/jose22_interspeech.pdf) changes training to manage the speed and accuracy tradeoff. The paper times decisions relative to keyword **end**. Hiding the beginning of a word requires an onset clock.
- [Contextual-utterance training for automatic speech recognition](https://arxiv.org/abs/2210.16238) studies using earlier utterances and a training-only teacher with more context. It motivates an experiment with a strictly past-only deployed model. Its recognition results cannot establish early detection rates here.
- [Multimodal prediction of profanity based on speech analysis](https://doi.org/10.1016/j.procs.2023.12.008) proposes combining speech and language. The reported English three-class score comes from predicting a color. It does not validate early identification of the six target forms in continuous speech.

[^file-1]: Research Mac · `artifacts/detection/early-head/selection.json`
[^file-2]: Research Mac · `artifacts/detection/onset-head/selection.json`
[^file-3]: Research Mac · `artifacts/detection/prefix-head/selection.json`
[^file-4]: Research Mac · `artifacts/detection/replay/int4/podcasts/deadline-audit.json`
[^file-5]: Research Mac · `artifacts/detection/replay/int4/podcasts/budgets.json`
[^file-6]: Research Mac · `artifacts/detection/replay/int4/podcasts/read-ahead.json`
[^file-7]: Research Mac · `artifacts/detection/replay/int4/calls/read-ahead.json`
[^file-8]: Research Mac · `artifacts/detection/replay/teacher/calls/read-ahead.json`
[^file-9]: Research Mac · `artifacts/detection/context-profile.json`
[^file-10]: Research Mac · `artifacts/detection/phrase-audit.json`
[^file-11]: Research Mac · `artifacts/detection/prior-text-dev.json`
