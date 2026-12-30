# Utterance and latency coverage matrix

This document defines cases the current smoke tests have not covered reliably.
It is both a corpus plan and an evaluation checklist for recorded or streamed
media, principally podcasts and songs. A case is not considered covered until
it contains multiple speakers or performers and has event-level timestamps.

## Scope boundary

Version 1 covers only an explicitly approved Tier 1 vocabulary of severe terms
and their direct inflections. The censor decision is acoustic: quoted,
educational, joking, and hostile uses are treated the same. Euphemisms,
general toxicity, speaker intent, and context-sensitive ordinary profanity are
out of scope until Tier 1 performance is established.

The preferred source is decoded PCM inside a media playback pipeline we
control. Capturing arbitrary audio produced by a different app is a separate
platform-access problem, not part of the detector benchmark.

The vocabulary itself should live in a private versioned manifest with:

- a stable target ID rather than the literal term in routine reports;
- approved pronunciations and common inflections;
- known benign near-homophones and containing words;
- a policy owner and reason for inclusion;
- language and locale boundaries.

## Utterance cases

### Position and surrounding speech

- isolated target with silence before and after;
- target at the beginning, middle, and end of a sentence;
- target immediately after speech, with no leading silence;
- ordinary speech immediately after the target, with no trailing silence;
- target joined to the preceding word through coarticulation;
- target joined to the following word through coarticulation;
- target crossing an audio callback, feature-frame, or model-window boundary;
- target starting before detector state has fully warmed up;
- target ending exactly as a silence reset becomes eligible.

### Multiplicity and timing

- two different targets with a long pause;
- two different targets with a short pause;
- two different targets back-to-back with no pause;
- the same target repeated two, three, five, and ten times;
- alternating targets in a rapid sequence;
- a target repeated faster than the model's nominal receptive window;
- a new target beginning while the previous censor gate is still open;
- a target immediately before and after a long non-target phrase;
- targets at sustained high rate for 10–30 seconds.

Each target in a sequence is scored separately. Detecting one region in a
five-token repetition is not five successful detections.

### Pronunciation and word formation

- canonical pronunciation;
- common regional and non-native accents;
- reduced, casual, and heavily coarticulated pronunciation;
- fast, normal, and unusually slow speech;
- elongated vowels or consonants;
- stutter, restart, and repeated first syllable;
- clipped beginning or ending;
- whisper, shout, vocal fry, laughter, crying, and breathy speech;
- sung or rhythmically chanted targets;
- direct inflections and compounds approved by policy;
- target as a phonetic substring of a longer benign word;
- possessive/plural endings and adjacent contractions;
- spelled-out letters, euphemistic substitutions, and deliberate obfuscation
  as labelled out-of-scope probes, so their accidental behavior is known.

### Speakers and mixtures

- podcast hosts, guests, announcers, actors, rappers, and singers;
- children, adults, and older voices where present in the target catalogue;
- pitch extremes and speech impediments;
- two speakers alternating rapidly;
- overlapping speakers where one or both say a target;
- target spoken over another foreground speaker;
- lead vocal with backing vocals or a chorus;
- target in sampled speech, an intro clip, advertisement, or inserted media;
- target repeated by delay, echo, or a production effect.

Whether backing vocals, samples, advertisements, and deliberately repeated
effects count as separate censor events is a product decision. It must not be
left as accidental model behavior.

### Media production and encoding

- clean studio podcast, remote podcast, archival recording, and field report;
- room tone, background bed, sponsor music, crowd, and sound effects;
- hard edits immediately before or after a target;
- crossfades and targets that cross a media-segment boundary;
- loudness normalization, limiting, clipping, denoising, and dereverberation;
- AAC, MP3, Opus, and other product-supported delivery encodings at the lowest
  expected bitrates;
- mono, stereo, unusual channel balance, phase cancellation, and downmixing;
- source sample-rate changes and resampling to the detector rate;
- variable playback speed where the player supports it;
- decoded gaps, discontinuous timestamps, duplicated segments, and stream
  reconnection;
- clean a cappella, sparse accompaniment, and dense full-band mixes;
- rap and other high-syllable-rate vocals;
- pitch correction, distortion, vocoder, reverb, delay, double tracking, and
  layered backing vocals;
- instrumental passages and target-like musical transients as negatives.

### Hard negatives

- near-homophones for every approved pronunciation;
- benign words containing a complete or partial target sound sequence;
- proper names, places, brands, and loanwords with similar phonemes;
- sentences deliberately packed with target-like syllable transitions across
  word boundaries;
- breaths, coughs, impacts, music transients, vocalizations, and laughter;
- lyric-like target phonemes produced by instruments or chopped samples;
- long-form clean speech from the actual deployment domain.

Hard negatives must be measured in hours. Clip-level accuracy can conceal an
unacceptable false-beep rate in continuous use.

## Delay cases

### Four distinct clocks

Every report must keep these separate:

1. `t_start`: first target phoneme in the input audio timeline.
2. `t_end`: last target phoneme in the input audio timeline.
3. `t_decision_audio`: amount of source audio accepted when the detector commits.
4. `t_decision_wall`: wall-clock commit time, including compute and scheduling.

Derived metrics:

```text
word_duration            = t_end - t_start
end_lateness             = t_decision_audio - t_end
onset_to_decision        = t_decision_audio - t_start
compute_and_queue_jitter = t_decision_wall - wall_time_for(t_decision_audio)

minimum_safe_delay = onset_to_decision
                   + censor_pre_roll
                   + compute_and_queue_jitter
                   + output_safety_margin

added_playback_delay = max(0,
                           minimum_safe_delay
                           - existing_decoded_media_lookahead)
```

This is why a detector that commits only 100 ms after the word ends can still
need a 600 ms playout buffer: the buffer must preserve the beginning of the
word, not only its ending. If a player already exposes 600 ms or more of decoded
future PCM, however, this requirement can be satisfied without adding 600 ms of
new user-visible delay.

For every media pipeline, also record:

- decoded-source cursor available to detection;
- source cursor currently committed to the output device;
- detector lookahead over that output cursor;
- compressed network buffer versus actually decoded PCM lookahead;
- startup time before uncensored playback may begin.

### Timing behaviors to exercise

- decision before the word ends, at word end, and after word end;
- partial hypothesis that never commits;
- late hypothesis that commits after its samples have played;
- stale hypothesis that survives a pause or contaminates the next phrase;
- detector reset immediately before, during, or after a target;
- two detection intervals that overlap and must merge;
- two adjacent targets that must remain independently countable;
- early false trigger that is later withdrawn;
- long target whose beginning exceeds a short buffer before commitment;
- target at media startup, end-of-item, seek, pause/resume, and reconnection;
- target at an edit, playlist transition, or encoded-segment boundary;
- callback-size and model-frame alignment jitter;
- inference queue backlog, CPU contention, thermal throttling, and memory
  pressure;
- decoder and output clock drift during a long item;
- buffer underrun/overrun and discontinuous timestamps;
- insufficient decoded lookahead even though compressed bytes are buffered;
- the detector falling behind real time and consuming its lookahead reserve.

## Censor-envelope cases

- enough pre-roll to cover initial consonants;
- enough post-roll to cover trailing consonants;
- beep versus mute versus spectral replacement;
- click-free fades into and out of the replacement;
- merged envelopes for adjacent/repeated targets without audible leaks;
- no short uncensored gap between rapid targets;
- no excessive censoring of surrounding innocent words;
- detector event arriving after part, but not all, of a target has played;
- output limiter behavior when a beep is mixed into loud input.

Measure both `leak_ms` and `overcensor_ms`. A binary “deadline met” value is not
sufficient.

## Corpus construction grid

The first training/evaluation grid should cross the most important dimensions
without attempting a full Cartesian product:

| Dimension | Initial cells |
| --- | --- |
| Context | isolated, sentence-initial, sentence-medial, sentence-final |
| Adjacency | silence, normal speech, no-pause speech |
| Multiplicity | single, repeated x2, x5, alternating x5 |
| Rate | slow, normal, fast, maximum intelligible |
| Delivery | normal, quiet, shout, elongated, stutter/restart |
| Podcast production | studio, remote/compressed, field/noisy, edited boundary |
| Music production | a cappella, sparse mix, dense mix, effected/layered vocal |
| Media pipeline | local file, on-demand stream, low-buffer live stream |
| Negative | near-homophone, containing word, cross-word phoneme match |

Minimum first pass per Tier 1 target:

- 30 speakers or performers for the first speech-focused pass;
- 10 isolated or sentence-embedded positives per speaker;
- 3 rapid-sequence utterances per speaker;
- at least 20 target-specific hard-negative utterances overall;
- separate speakers for train, validation, and frozen test sets.

Synthetic speech can expand acoustic conditions, but no acceptance result may
be based solely on synthetic voices.

## Latency optimization order

1. Establish event recall and hard-negative precision with at least 750 ms of
   detector lookahead; report podcast and music results separately.
2. Train a causal framewise model emitting scores every 10–20 ms.
3. Tune temporal smoothing, trigger threshold, pre-roll, and post-roll jointly.
4. Plot the fraction of completely censored events against candidate delays
   from 250–750 ms in 25 ms steps.
5. Optimize for the smallest delay whose frozen-set p99 still has positive
   margin, then reserve device scheduling headroom.
6. Subtract measured decoded-player lookahead to calculate added user-visible
   delay for each integration mode.
7. Quantize and benchmark the identical model on the oldest supported device.
8. Repeat under thermal load, seeking, segment changes, and long-running media.

Do not optimize average latency at the expense of rare leaks. The principal
result is a delay-success curve plus the worst misses, not a single mean.

## Initial acceptance gate

- isolated Tier 1 event recall: at least 99%;
- sentence and rapid-sequence event recall: at least 95%;
- false censorship: fewer than one event per hour of in-domain clean speech;
- leaked target audio: 0 ms for at least 99% of events at the candidate delay;
- p99 positive deadline margin after device safety allowance;
- detector throughput consistently faster than real time, without exhausting
  available decoded lookahead;
- no callback errors, allocations, locks, or model initialization on the audio
  render thread.

These are initial engineering gates, not final product policy. Any vocabulary
change creates a new model and evaluation version.
