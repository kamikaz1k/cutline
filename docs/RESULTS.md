# Prototype results

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

Test host: M1 Max MacBook Pro, macOS 26.5.2. Fixtures used the Samantha macOS
voice and 16 kHz mono PCM. These are smoke tests, not accuracy validation.

## Latency

The continuous-sentence fixture placed `damn` at 5.96–6.16 seconds. Detection
arrived after 6.40 seconds of audio:

- trailing acoustic latency: 240 ms;
- CPU decode step: about 3 ms;
- 600 ms playout delay: deadline met with 100 ms margin;
- 500 ms inferred result: approximately 40 ms late after including 60 ms
  pre-roll.

In the isolated-word fixture, four detected events had trailing acoustic
latencies of 77–240 ms. With a 750 ms buffer, all four met their censor deadline
with 90–210 ms margin.

CPU processed the clips around 45–50 times faster than real time when pacing was
disabled. Model initialization was about 500 ms and happens before streaming.

The ONNX Runtime Core ML provider produced identical acoustic timestamps, but
was slower for this tiny stateful model: about 1.85 seconds to initialize, 12.9
ms for the triggering decode step, and 10.8 times real-time offline throughput.
The CPU provider is the current default; device benchmarking may change that
decision on an iPhone.

## Accuracy warning

At per-keyword boost `2.0` and threshold `0.20`:

- detected: `fuck`, `fucking` (reported as `FUCK`), `shit`, `asshole`;
- missed in the isolated-word fixture: `damn`, `bitch`;
- detected `damn` correctly inside a continuous sentence;
- false positive: the clean word `dam` triggered `DAMN`;
- near-homophones `duck`, `ship`, `sit`, `beach`, and `batch` did not trigger in
  the small negative fixture.

This is enough to validate the buffering architecture but not enough to select
the model for production.

## Live stale-hypothesis correction

Two initial live runs produced six total detections. Four missed the 750 ms
deadline because the generic KWS model retained weak hypotheses for 1.8–6.6
seconds. CPU inference remained 3–8 ms and there were no audio callback errors.

Replaying the available 29.9-second recording without segmentation reproduced
three stale detections with deadline margins between -4.83 and -6.15 seconds.
Replaying it with the default 350 ms / -35 dBFS silence reset removed every
stale event. The remaining detection arrived with +370 ms margin.

The reset prevents phonemes from being combined across separate phrases. It
does not improve model recall: a keyword that never commits before the silence
boundary is still a miss. Future live runs preserve unique raw and censored WAVs
so recall can be evaluated independently from stale-trigger suppression.

## Conversational stress evaluation

Session `20260906-150547-959` intentionally included isolated targets, targets
inside uninterrupted sentences, and multiple rapid targets without pauses. The
stock detector produced four eventual events, but only one was usable within
the 750 ms buffer; three were stale rejections. Independent transcription found
at least ten recognizable target tokens and the speaker reported approximately
fifteen actual targets. Practical event recall was therefore only about 7–13%.

Increasing keyword sensitivity did not materially change the result. Replaying
with the 320 ms chunk-16 encoder found two timely regions rather than one, but
still missed or collapsed most rapid repetitions. This confirms that silence
reset and threshold tuning are corrective controls for stale hypotheses and
false alarms, not a recall solution. The generic model is now a no-go for the
accuracy path.

The next detector should be a small causal framewise model trained on a narrow
Tier 1 vocabulary, including rapid repetitions and hard negatives. See
`EXPERIMENT_JOURNAL.md` and `UTTERANCE_LATENCY_MATRIX.md`.

## Recommended gate before an iOS build

Create a labelled corpus containing at least:

- 100+ examples per censored word across speakers, accents, rates, and noise;
- inflections and compounds;
- near-homophones and legitimate words that contain similar phonemes;
- music, overlapping speakers, shouting, and compressed call audio.

At a 750 ms buffer, require:

- at least 99% profanity recall for the agreed vocabulary;
- a false-positive rate acceptable for the product context;
- p99 deadline margin above 100 ms on the oldest supported iPhone;
- no audio-thread allocations, locks, or model initialization.

If recall cannot meet the gate, keep the ring-buffer code and replace the stock
KWS model with a profanity-specific phoneme/CTC detector.
