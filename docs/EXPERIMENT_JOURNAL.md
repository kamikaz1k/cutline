# Experiment journal

This is the append-only decision and experiment log for the realtime audio
censor. Detailed machine-readable timing remains in `artifacts/*-report.json`;
this file records why an experiment was run, what was learned, and what changes
next.

## Working objective

Build an on-device censor for recorded or streamed media, principally podcasts
and songs, using a deliberately small Tier 1 vocabulary of severe, unambiguous
terms. When the product controls decoding, run detection ahead of the render
cursor and consume existing player lookahead before adding any new playback
delay. Optimize added delay only after the agreed vocabulary meets a strict
recall and false-positive gate. Broader profanity, context-sensitive language,
and intent classification are deferred.

Primary product metrics:

- event-level recall, including every word in a rapid repeated sequence;
- false censorship events per hour of clean continuous speech;
- leaked target audio in milliseconds, not merely utterance-level accuracy;
- excess censored audio in milliseconds;
- minimum safe playout delay at p50, p95, p99, and worst observed case;
- inference time and audio callback health on the oldest supported device.

## 2026-09-06 — Generic KWS feasibility and pivot

### Direction tested

Use sherpa-onnx's stock bilingual 3M-parameter Zipformer keyword spotter, a
delayed PCM ring buffer, and timestamped beep insertion. Test whether an
off-the-shelf open-vocabulary detector can meet a sub-second censor deadline.

### Findings

- The buffering architecture works: when the detector commits promptly, a
  750 ms delayed stream can still replace the target samples.
- Model computation is not the bottleneck. Decode steps were generally 3–10 ms
  on the M1 Max, and model initialization was approximately 0.5 seconds.
- Synthetic isolated-word smoke tests found four of six configured words. The
  clean word `dam` falsely triggered `DAMN`.
- Initial live runs exposed stale partial hypotheses. Weak phonemes could be
  retained for 1.8–6.6 seconds and later committed as an obsolete detection.
- A 350 ms low-energy reset removes those cross-phrase stale commits, but does
  not recover missed words.
- In session `20260906-150547-959`, the speaker intentionally tested isolated
  targets, targets embedded without a sentence break, and rapid repetitions.
  The stock detector produced four eventual events: one was usable and three
  were stale. Independent transcription indicated at least ten confidently
  recognizable target tokens and likely about fifteen actual target tokens.
  Practical event recall was therefore roughly 7–13%, depending on the true
  token count.
- Raising keyword sensitivity did not materially improve that replay. Moving
  from the 160 ms chunk-8 encoder to the 320 ms chunk-16 encoder recovered only
  a second timely region and still collapsed or missed rapid repetitions.
- Core ML execution through ONNX Runtime was slower than CPU for this tiny
  stateful model on the test Mac. That result does not rule out a native Core ML
  implementation on iPhone.

### Decision

The stock model is a no-go for accuracy, but the delayed-stream architecture is
still valid. Pivot to a custom causal detector trained specifically for Tier 1
targets. Use a framewise output so adjacent/repeated targets can produce
separate events. Prefer a small BC-ResNet, MatchboxNet-style network, or similar
temporal model. Full fine-tuning or training from scratch is appropriate; LoRA
is not needed for a model of this size.

### Data and retention decision

- Automatically expire ordinary live recordings; keep only the newest eight
  sessions for at most seven days.
- Pin recordings with durable evaluation value. Sessions
  `20260906-150412-454` and `20260906-150547-959` are current pinned cases.
- A retained recording is not a labelled example until target start/end times
  and per-event ground truth are attached.

### Next experiment

Before training, create the utterance and latency coverage matrix in
`UTTERANCE_LATENCY_MATRIX.md`. Then label the two pinned recordings with exact
word intervals and use them as a frozen regression set. Do not tune thresholds
against the regression set.

## 2026-09-06 — Scope correction: recorded media is primary

### Product clarification

The primary source is recorded media such as podcasts and songs, not live
microphone speech. Bluetooth routes, microphone echo, and live voice capture
are therefore not first-phase corpus requirements.

### Consequences

- The preferred integration point is decoded PCM before the app's render
  cursor. The detector can process future samples already available to the
  player and schedule a replacement before those samples are audible.
- Existing decode/player lookahead reduces the delay we must add. For an
  on-demand podcast or locally available file, the added delay may be near zero
  after startup even though the detector itself uses several hundred
  milliseconds of acoustic context.
- A genuinely low-buffer live broadcast still needs the delayed ring-buffer
  path. Both modes should use the same detector and timestamp/envelope logic.
- Corpus emphasis moves to studio and remote podcast speech, lossy media
  codecs, edits and segment boundaries, stereo/downmix behavior, background
  beds, singing, rap, vocal effects, backing vocals, and dense music.
- Access to decoded PCM is a deployment prerequisite. Processing media inside a
  playback pipeline we control and capturing arbitrary output from another app
  are different platform problems and must be evaluated separately.

### Decision

Maintain two latency results:

1. detector-required lookahead, an intrinsic model/timing measurement; and
2. added user-visible delay after subtracting lookahead already supplied by the
   media pipeline.

The first trained corpus will contain a podcast track and a music/vocals track.
Podcast accuracy is the first milestone; music is reported independently so a
strong podcast result cannot conceal weak sung-vocal recall.

## 2026-09-07 — Two product experiment legs

### Product clarification

The golden path is a source-agnostic iPhone audio device or codec-like layer:
all outbound audio from Spotify, YouTube, Apple Music, podcast apps, and similar
sources would be delayed, censored, and then sent to the selected output. A
second path may use preprocessing or source lookahead to approach zero added
latency with the least user intrusion.

### Platform research findings

- A product needs output replacement, not just capture. A copy of system audio
  is useless for censorship if the uncensored copy is already audible.
- AUv3 effects run only when a host application selects and instantiates them;
  they are not documented as mandatory system-wide inserts.
- AudioDriverKit is unavailable on iPhone. On M-series iPad it is for physical
  audio devices, not a general virtual output device.
- Legacy ReplayKit capture APIs are deprecated and incompatible with
  `AVPlayer` content.
- Beta iOS 27 ScreenCaptureKit is the first promising public source-agnostic
  capture candidate. It supports user-selected full-display audio capture and
  background execution, but Apple does not demonstrate muting/replacing the
  source application's local output.
- `AVAudioSession` can mix, duck, or interrupt other sessions. Ducking is
  temporary attenuation, not a clean per-app mute-and-reroute primitive.
- Spotify's official developer policy requires keeping Spotify content in its
  original form. YouTube's API policy prohibits separating or modifying its
  audiovisual components. Provider partnerships and system/hardware
  interposition must therefore be considered separately from ordinary SDK use.

### Decision

Create the plan in `IOS_SYSTEM_AUDIO_EXPERIMENTS.md`.

Leg A begins with a binary iOS 27 ScreenCaptureKit experiment using a
deterministic chirp transformation instead of ML. It passes only if another
app's audio can be captured in the background, its original output can be made
inaudible without stopping it, and only our delayed transformed audio is heard.
If replacement fails, the pure software universal path stops; AUv3 remains a
controlled benchmark and external audio hardware becomes the universal path.

Leg B begins with open podcasts: preprocess episodes or generate verified
censor-timeline sidecars and apply them in a cooperating player/feed. Provider
apps are evaluated individually for technical access and policy permission.

### Next experiment

Obtain Xcode with the iOS 27 SDK and a matching iPhone. Implement only capture,
passthrough delay, chirp replacement, timing logs, and background lifecycle.
Do not integrate the detector until the uncensored-original suppression gate is
proven.

## 2026-09-07 — Registered output target becomes Leg A2

### Question

Can the censor appear as a normal audio destination—similar to a Bluetooth
speaker—so arbitrary apps route into it without the ScreenCaptureKit sharing
experience, and can it forward only processed audio to the desired output?

### Findings

- The beta iOS 27 MediaDevice framework is the closest public API match. A
  Media Device Extension can publish third-party playback hardware in the
  system media picker and receive real-time mixed system audio through an audio
  server driver plug-in.
- This is route interposition, not copy capture: selecting the published device
  makes it the output destination. Exclusive routing and target-app coverage
  still require device tests.
- Apple's documented architecture represents remote playback hardware. It does
  not promise that an app can publish a wholly local virtual endpoint and then
  send the processed stream back to the built-in speaker or already-selected
  AirPods.
- Core Bluetooth lets apps expose GATT services. It does not expose an app-level
  API to register as an A2DP speaker. AccessorySetupKit pairs real accessories;
  it does not create virtual audio routes.
- A physical receiver—initially software on a Mac or small Linux computer—can
  prove the framework path before committing to custom hardware. A later
  product may be a USB-C adapter, integrated headphones/speaker, or Bluetooth
  receiver. Relaying from Bluetooth input to separate Bluetooth headphones
  adds a second codec and buffering hop.
- Media Device Extensions require a managed Apple entitlement and iOS 27. The
  container app must be narrowly dedicated to delivering/explaining the
  extension, so entitlement approval and App Store acceptability are early
  product gates.

### Decision

Promote MediaDevice to Leg A2 and make it the preferred low-intrusion universal
experiment. Keep ScreenCaptureKit as A1 but demote it to a no-accessory
fallback. Limit a same-phone virtual-loopback attempt to a one-day feasibility
probe; do not base the architecture on undocumented behavior.

### Next experiment

Request the Media Device Extension entitlement. In parallel, define a minimal
receiver protocol and create a Mac/Linux receiver that can announce itself,
accept timestamped PCM, play it, and return timing telemetry. The first iPhone
build should use passthrough and a deterministic chirp—not ML—to prove route
selection, no uncensored local leakage, target-app coverage, transport latency,
drift, dropouts, and one-hour stability.

## 2026-09-08 — No-hardware constraint closes universal Leg A

### Product clarification

The product must be software-only on iPhone. An external receiver, dongle,
speaker, computer, or other hardware endpoint is not acceptable. The
ScreenCaptureKit consent/sharing experience is also too intrusive.

### Findings

- MediaDevice does not satisfy the constraint. Its public iOS 27 design
  publishes remote playback hardware and requires a remote-streaming output
  device; it does not document a local virtual-output loopback.
- Core Bluetooth cannot turn an iOS app into an A2DP system audio destination.
- AudioDriverKit isn't available on iPhone and Apple limits it to physical audio
  devices. Apple's virtual audio-device plug-ins and process audio taps are
  macOS facilities.
- AUv3 effects require a host app to find and instantiate them. Existing Spotify,
  YouTube, and Apple Music apps do not automatically route through arbitrary
  third-party AUv3 effects.
- `AVAudioSession` manages the calling app's own session and routes; it does not
  expose another app's decoded PCM or install a mandatory system output insert.

### Decision

Reject MediaDevice/A2 and external-accessory/A4 while the no-hardware constraint
holds. Do not spend time requesting the Media Device entitlement or building a
receiver. ScreenCaptureKit/A1 is archived platform research rather than a
candidate product experience.

There is no documented public App Store API for a source-agnostic, system-wide,
software-only audio interposer on iPhone. Universal operation inside unmodified
Spotify, YouTube, Apple Music, and similar apps is therefore platform-blocked.

### Next experiment

Concentrate on Leg B software paths: preprocess open podcast media, publish a
censored feed, build a cooperating player, or integrate timestamped censor
intervals with providers willing to cooperate. Continue detector work inside a
controlled player graph, where latency and censorship guarantees are measurable.

## 2026-12-26 — MatchboxNet, delayed PCM and a local iPhone player

**Question.** Can a small, locally trained detector mark complete words before delayed playback?

**Change.** Reused the NVIDIA MatchboxNet encoder and trained a frame classifier with six outputs. Combined two voice generators, human read speech, spontaneous interview clips and clean examples. Compared different contexts, supervision and gain settings. Retained the original sherpa-onnx prototype.

**Result.** At 500 ms the selected detector covered 87 of 142 Kokoro words, 9 of 72 expressive Qwen words, 42 of 137 read words, 15 of 172 DC interview words and none of 16 marked words in 34 complete calls. Float32 probability normalization brought the native short-clip totals into agreement with PyTorch. The one-minute native stream returned all 3,000 blocks. Three round trips exceeded 20 ms.

**Decision.** Keep the research checkpoint and local player for listening and timing. Speaker-diverse conversational positives remain the priority. Additional confusing clean examples helped synthetic validation more than interview validation. Leave system routing separate. Actual Neural Engine utilization, power and sustained timing on an iPhone remain unmeasured.

**Evidence.** [Detailed results](MATCHBOX_RESULTS.md) and [setup, sources and reproduction](MATCHBOX.md).

## 2026-12-27 — Fine-tuning on real podcasts

The locally retained NaturalVoices sample supplied 30,768 training clips after quality and overlap checks. The small detector ran six full comparison recipes on the M1 Max using PyTorch MPS. They shared an architecture and used different starting weights, inputs or timing targets. The 108 epochs and 89,928 updates cover all six runs. Training took 78m 58s including validation. The last two runs used cached examples and overlapped input preparation with GPU computation.

The development selection picked epoch 9 of `nv-timing`. The [frozen test](PODCAST_RESULTS.md) improved full coverage at 500 ms from 38 to 269 of 938. It made 16 false cuts in 10.345 clean hours. None of 16 marked words in the independent calls was covered. The [split audit](PODCAST_SPLIT_AUDIT.md) and [reproduction guide](PODCAST.md) include known limitations, exclusions and retained inputs.

## 2026-12-27 — Separating recognition from response time

The project priority shifted to accuracy and speed. Further phone integration is on hold. The [feasibility study](DETECTION_PROTOCOL.md) restored disputed development and test references while preserving the training manifest. Offline Parakeet recovered 916/951 target classes. Waiting for the streaming recognizer to emit a target spelling usually took 740 ms of input. A small trainable classifier reading two hidden layers of a frozen 638M-parameter streaming encoder brought the median input delay to 340 ms. These medians use different matched sets.

The two 5.52 MB student models lost most of that advantage. Keeping 16 pretrained layers and distilling the classifier preserved more. Full-depth 4-bit weights qualified for paired replay against the full-depth FP16 version. Two additional heads explored earlier training targets. [Their development results](LATENCY.md) are saved. The shorter-delay work paused before a held-out comparison to finish the 500 ms reference.

## 2026-12-27 — Closing the 500 ms comparison

The [single-stream replay](DETECTION_RESULTS.md#single-stream-replay-at-500-ms) finished all five sources for both full-depth models. Each version processed 14,754 recordings, or 27.28 hours. The 4-bit version kept the encoder, head and streaming decoder. Its reduced weights ran through the original audio at 7.35× speed on this Mac, versus 5.58× for FP16. The 4-bit Staged + text detector signaled 736 of 938 podcast words within 500 ms and covered 721 completely with a 500 ms playback buffer. FP16 signaled 742 and fully covered 724. On ordinary controls they raised 2.51 and 2.32 false alerts per hour respectively. Calls and read speech remain much harder.

The [deadline and context checks](LATENCY.md) traced the misses to late or missing evidence. None of the 202 misses at 500 ms in 4-bit Staged + text came from waiting for compute on an otherwise timely input. An acoustic decision can use past features and incomplete sounds before the corresponding text appears. The decoder had the exact previous two words available by onset for only 39 of 683 eligible development targets.

## 2026-12-27 — Allowing the opening phoneme

The [exploratory check](DETECTION_FIRST_SOUND.md) keeps the trained detector, predictions and false-alert counts fixed. For an /f/ beginning, require the edit to hide the vowel and all following sounds. At 250 ms of simulated playback delay this moved 4-bit Staged + text from 10 fully covered words to 387 acceptable edits of 938. The corresponding totals were 7 at 99 ms and 739 at 500 ms. The early result is sensitive to the automatic phoneme estimates and output block schedule. The next test should check what people can hear using independent word and phoneme times, naturally timed continuous speech and matched clean interruptions per hour. In the 250 ms recheck of newly passing single-target clips with one alert, Parakeet retained six of 173 previously recognized words starting with /f/ and 51 of 155 others. Earlier training runs remain paused.

## 2026-12-27–28 — Hearing both approaches on a single recording

**Question.** Could a general recognizer replace an early alert model if a player can look ahead?

**Result.** On the [paired podcast recording](../podcasts/Comparison.md), Apple Speech and Nemotron covered 4 and 79 complete words out of 116 with a matching alert at 500 ms. At three seconds they covered 112 and 107 respectively. The Cutline Pods player exposes both choices for controlled RSS playback. Its listening controls and the benchmark are separate.

**Decision.** Give prerecorded content a longer available preview when practical. Keep the live task causal and score audio leaving a bounded queue.

## 2026-12-28 — Earlybird and the two ends of a mute

The [stock comparison](EARLYBIRD.md) on a partial 385-word sample gave Earlybird an advantage at 100 ms but no clear advantage at 250 ms. We tried deadline classifiers, teacher labels, varied input alignment and updating two speech layers. A fixed detector reached 532 of 938 at 250 ms. Per-delay decisions and a learned activity signal for extending cuts gave 551. The [local study](EARLYBIRD_LOCAL.md) measured median updates of 2.37 ms on Earlybird and 9.48 ms on the larger detector. Fully audible misses remained high.

## 2026-12-28 — Second classifier and intermediate features

On Modal, the [second classifier](EARLYBIRD_RECOVERY.md) reached 586 at 250 ms under the original 20 ms editing grid. It left 299 completely untouched, the same count as adaptive Earlybird. A simpler Direct variant reached 589 within the two earlier negative limits. [Feature probes](EARLYBIRD_FEATURES.md) supported keeping intermediate speech states. The [compute comparison](EARLYBIRD_MODAL.md) measured the first 1,000 classifier training batches at 23.24 times the historical Mac throughput.

## 2026-12-28 — Tuning all 24 Nemotron speech blocks

The [first full encoder experiment](NEMOTRON_FINETUNE.md) improved on freezing the speech encoder at every delay. At 250 ms one matched preset trailed Direct by seven words. Halving the cut grid from 20 ms to 10 ms brought the same alerts from 582 to 597 while keeping 20 ms of safety. The 116-word continuous replay favored Direct. We kept the earlier baselines and separated decision cadence from edit precision in the next study.

## 2026-12-28 — Twenty millisecond detection on one H100

The [registered comparison](CADENCE20_PROTOCOL.md) updates the first eight blocks on four staggered histories and the remaining 16 every 80 ms. A single 12-epoch run completed 6,612 batches. Both checkpoints were retained. All selected rules used epoch eight. The temporary cloud volume was removed. Modal billed $0.972 in compute.

Using the first-sound allowance and 10 ms edits, the [primary comparison](CADENCE20.md) changed 102 / 597 / 741 to 156 / 602 / 700. Ordinary and similar false alerts both fell in the isolated replay. Only the 100 ms result gained coverage without increasing either category on continuous playback. The small 250 ms advantage hides 82 more whole-word mutes and 29 additional seconds removed outside marked spans. All test and training onsets fall on an 80 ms grid, motivating a [separate recording offset check](CADENCE20_SHIFT_CHECK.md).

**Recording offsets.** Replaying all 10,610 clips with 20, 40 and 60 ms of leading silence gave 141 to 156 successes at 100 ms across the four alignments, with 106 words passing at every offset. The recalibrated 80 ms rule passed 44 at every offset. The fast rule increased one or both false-alert categories against that control at each offset. See [paired timing results](CADENCE20_TABLES.md#shift-the-waveform).

**Same input for both models.** At 100 ms, [replaying adaptive Earlybird](CADENCE20_TABLES.md#earlybird-on-the-same-shifted-clips) on those inputs gave the new detector gains of 54, 47, 55 and 41. Ordinary and soundalike false alerts fell in the first three comparisons. At +60 ms ordinary errors increased from 22 to 27 while soundalikes fell from 11 to four. Earlybird protected the same 21 targets at all four offsets, versus 106 for the new detector. The thresholds stayed fixed.

**Decision.** Keep the 100 ms candidate for research. Run the next comparison on unfamiliar uninterrupted episodes with manually checked timing. Continue to use Direct as a 250 ms comparator and staged Nemotron at 500 ms. Keep the audio and checkpoints private. A [draft article](CUTLINE_STORY.md) and [aggregate-only preview](HUGGING_FACE.md) describe the sequence of experiments.

## 2026-12-29 — Experiment priorities

**Planning decision** — Use [Research ideas](RESEARCH_IDEAS.md#experiment-priorities) for open experiments and this journal for outcomes. E01 compares the frozen leaders on unfamiliar episodes. E02 is the first model comparison, teaching a small Earlybird detector with the original and fine-tuned Nemotrons. The [20 ms offset results](CADENCE20_TABLES.md#shift-the-waveform) and [continuous replay](CADENCE20.md#keep-the-state-across-clips) make the choice of teacher uncertain. The size and coverage targets are proposals. No new run occurred.

## 2026-12-29 — Phone choices and Earlybird distillation

Prepared the [five-way E02 comparison](EARLYBIRD_DISTILL_PROTOCOL.md). Both teachers scored the training data, including 7,560,496 updates on the 20 ms clock. The feature-only payload is ready locally. A fresh Modal authorization is pending. No E02 fit has started.

Started [E01](PHONE_VALIDATION.md) with the existing contenders and locked inputs. Verified 114 edits against the Swift player and tested the 24.3 MB Earlybird incrementally on all 91 new podcast target clips. The [private dashboard](LOCAL_DEMOS.md#dashboard) separates the original research costs from the player’s mute timing. The [blind player](LOCAL_DEMOS.md#blind-listening) covers the 19 independent excerpts and five selected clean interruptions.

**Existing compact model.** In a [separate cutoff check](COMPACT_CUTOFF_PROTOCOL.md) we kept all weights fixed and raised the threshold using development controls only. The [historical replay](PHONE_VALIDATION.md#can-the-existing-earlybird-meet-the-limits-with-a-stricter-cutoff) reproduced all three original scores. At 100 and 250 ms even the strict cutoffs caused 9 and 10 soundalike alerts against ceilings of 4 and 5. At 500 ms the existing cutoff passed both ceilings with 663 timely mutes. Raising it reduced that to 639 or 568. No new cutoff advances. This result covers the existing classifier only.

**E01 baseline validation complete.** Both Swift models finished 1,989,534 packets across seven audio sets. The [phone comparison](PHONE_VALIDATION.md) puts original Nemotron first at 500 ms for coverage and foreground device speed. Under the app’s timing on the 938 familiar targets, original covered 755 and left 100 untouched. Tuned covered 702 and left 222 untouched. On 8.92 hours of new unbroken conversation, Tuned had 30 extra alerts versus 56 original and 43 Earlybird. On clean soundalikes the counts were 3, 11 and 8 respectively. At 250 ms Tuned covered 610 on the larger benchmark with 312 whole words. At 100 ms it covered 173. Keep both phone models. Wait for the E02 results before advancing any new compact model.

**E08 initial check.** In the [matched context check](PHONE_VALIDATION.md#can-preceding-speech-alone-explain-a-change), compare the exact same audio after a reset or with preceding excerpts from that recording. At 500 ms, original gained one on the 22 independent targets and five on the 77 exploratory targets. Tuned gained zero and two. Earlybird stayed level. Intervals include zero. Earlier speech also changes detector state, so this alone cannot establish predictive language understanding.

## 2026-12-29 — E02 results on the locked benchmark

**Outcome.** One [Modal comparison](EARLYBIRD_DISTILL.md) completed all five independent runs and 50,370 batches. Initializing and fitting took 1,118 seconds on one H200. All 15 weight files were verified on the Mac before removing temporary cloud staging and the CLI profile. A classifier-only checkpoint and a checkpoint with joint speech-layer updates were retained for every run.

**Selection.** We evaluated 3,600 combinations on 9,196 development clips and froze 30 decisions before test inference. At 100, 250 and 500 ms respectively, the choices were labels alone at epoch four, Tuned as teacher at epoch six and Original as teacher at epoch four. Each complete model occupies 26.3 MB. The [three-profile archive](PHONE_REPLAY.md#e02-stages) occupies 48.4 MB.

**Decision.** None passed the joint target. On the original clock allowing the first sound, the three picks caught 123, 546 and 648 of 938 words against floors of 149, 572 and 704. The first two exceeded the soundalike ceilings by five and two. At 500 ms, 274 words never crossed the correct-class threshold. On 155 words only Original caught in time, 147 came from its first acoustic check and eight from the second. The spelling fallback explained none of the 155. Keep the phone models. Run E01 on the three chosen students and retain the [paired results](PHONE_VALIDATION.md#comparing-the-chosen-compact-models-with-the-previous-leaders). E11 tests two preferences with the faster phone model. E12 considers class-specific calibration on development data.

## 2026-12-29 — E01 validation and the phone decision

**Scope.** Replayed the two iPhone detectors, the 24.3 MB Earlybird at 500 ms and the three development-selected E02 finalists on the same recordings. The 49.27 hours for E02 include repeat passes and shifted clips. The three joined replays add 13.24 hours and reuse the positive podcast examples. Keep the 22 independent targets, 77 exploratory targets, 41 interview words and 22 conversation words separate. The original 938 are the historical benchmark.

**What would a listener hear?** Under app timing, Original at 500 ms covered 755 words and left 100 wholly audible. Tuned covered 702 and left 222 wholly audible. After merging mutes in 8.92 hours of conversation, switching from Original to Tuned avoided 41 unrelated gaps and added 17 elsewhere. That is a net drop from 54 to 30. Off-target cuts can include pauses, missing labels and unmarked variants.

**Compact decision.** E02 at 500 ms covered 652 of 938 and left 271 untouched. It triggered 26 extra alerts in conversation against 30 for Tuned. Excluding one of four speaker pairs erased that difference. E02 reached 16 of 22 new podcast words and 20 of 41 interview words, versus 20 and 30 for Original. The earlier Earlybird remains a comparison. Neither small model has demonstrated the required coverage or an iPhone runtime.

**Recommendation.** Keep the existing 500 ms choices and describe them as “Catch more words” and “Fewer interruptions.” Tuned at 250 ms is the shorter option. The 100 ms models miss too much. The next product question is E11, whether a quieter rule can provide both modes with Original. E12 checks class-specific cutoffs for the compact model. Neither follow-up has started.

**Retained evidence.** [Report](PHONE_VALIDATION.md) · [One-page comparison](../output/pdf/cutline-listening-choices.pdf) · [Private playlist setup](PHONE_REPLAY.md#listen-without-model-names) · [Paired counts](PHONE_VALIDATION.md#original-versus-tuned-on-the-earlier-938-words) · [Checks and replay](PHONE_REPLAY.md)

## 2026-12-29 — E13 Nemotron depth and precision

**Question.** Could a smaller FastConformer match our earlier leaders at 100, 250 and 500 ms without raising either false-alert count? The [protocol](DEPTH_PROTOCOL.md) set a second milestone at 95% of prior catches and kept the opening phoneme allowance.

**Run.** Trained four models on one Modal A100 for $2.18. Each used a frozen acoustic front end, the first 16, 12, 8 or 6 pretrained blocks, timed labels and signals from both full-size teachers. Five classifier passes preceded seven passes updating every retained block and the classifier. Saved passes 8 and 12. Checked causal inference and locked settings separately for 4-bit and FP16 exports on development speech.

**Outcome.** No file met either milestone. Every depth exceeded at least one control count at 100 and 250 ms with its primary rules. At 500 ms, 8 layers caught 555 words with 21 ordinary and 7 soundalike alerts. Six layers caught 531 with 22 and 9. Original caught 741 with 26 and 13. Both smaller settings also held the separate controls at that delay. The smallest file occupied 98.4 MB. Higher precision on six layers added 18 timely catches at 500 ms after recalibration and took 319.4 MB. The 24.3 MB Earlybird already reached 663.

**Decision.** Leave the app as it is. Prioritize E11 for listening options and E12 for class-specific calibration. E14 tracks a narrower architecture. This run cannot isolate the teachers’ contribution without a labels-only control.

**Retained evidence.** [Findings](DEPTH_RESULTS.md) · [Tables](DEPTH_TABLES.md) · [Replay](DEPTH_REPLAY.md) · [Weight locations](DEPTH_REPLAY.md#what-is-saved) · [Local listening setup](DEPTH_REPLAY.md#hear-the-differences)

## Entry template

### YYYY-MM-DD — Short title

**Experiment ID and link to the protocol**

**Question:**

**Change from previous run:**

**Dataset and frozen split:**

**Model/configuration:**

**Results:**

**Artifacts retained:**

**Decision and next experiment:**

### 2026-12-30 — E18 · Cutline Pods Build 12

We chose **TinyASR with a 3 s preview and Bleep for prerecorded podcasts**. The [same-player comparison](PODCAST_PLAYBACK.md) covered 105/116 words with the first sound allowed and 102/116 in full. It touched 4/120 clean clips. The earlier Nemotron 500 ms setting covered 89/116 with allowance and touched 9. At equal preview, Nemotron covered 108 but removed 356.04 s of audio against 99.40 s. This is a playback decision. Keep the 100, 250 and 500 ms live benchmarks unchanged.

The [iPhone check](../podcasts/README.md#build-12-with-tinyasr) covered eight whole words on the 50.97 s listening sample with no cuts on its four clean clips. All ten transport checks passed. Measure sustained listening, power and misses on unfamiliar shows before drawing broader conclusions.
