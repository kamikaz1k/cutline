# Is the opening sound alone acceptable?

[Original 500 ms results](DETECTION_RESULTS.md) · [Latency and context](LATENCY.md) · [Reproduction](DETECTION.md)

The listener may hear up to the first phoneme if the filter covers **everything from the second phoneme to the end of the word**. For example, the start of an /f/ can pass. A portion of the vowel after /f/, an exposed ending or an unedited short word still fails. Completely covered words also pass. This is a proposed listening criterion, separate from the original strict score.

## Rules for this follow-up

This is an exploratory reanalysis of saved podcast decisions. The original test results and word times were already known when this question was asked. Preserve the original vocabulary, word matching, event times, queue, false alarms and edit lengths. Use phoneme boundaries only for scoring. Allow no new credit for unrelated edits. Use all 938 timed targets as the primary denominator. Give full credit to strict successes with no phoneme alignment, and no extra credit for missing boundaries. Check the two /f/ spellings together and report the remaining words separately. A vowel at the start of a word may reveal more than a consonant.

- Use the [PocketSphinx two-pass alignment API](https://pocketsphinx.readthedocs.io/en/stable/pocketsphinx.html#pocketsphinx.Decoder.set_alignment) with its US English model and the canonical dictionary pronunciations, locally on CPU. Use [version 5.1.1](https://pypi.org/project/pocketsphinx/5.1.1/). Given the marked word and its original endpoints, estimate the transition from phone one to phone two on a 10 ms grid. Supply 80 ms of silence at either edge of the word. Check that this transition is strictly inside the marked interval. This estimate is conditional on the supplied transcript and word boundaries.
- Independently attempt an alignment of each entire clip against the original transcript with 160 ms of silence at either edge. Require every token in the lexicon, an exact transcript path and the expected initial phone. Use the same acoustic model, so the errors are correlated. For a consistency check require both word edges within 80 ms of the original and first transitions within 40 ms of each other. Report this subset with its own denominator. Also move the estimated transition 40 ms earlier or later, keeping it inside the word. This sensitivity range is not a confidence interval.
- Use the recorded computation and backlog of the frozen Staged + text and Blend detectors at both weight precisions. Replay the original 500 ms window unchanged. For hypothetical 99, 100 and 250 ms delays, start the first output block at the chosen delay, then release one block every 20 ms. Keep the 20 ms editing margin and the 240 ms forward reach. Calculate the first editable output block, with no access to future sound. An earlier alert alone earns no credit for a missed ending. Separately count how often an ideal editor could still reach the transition at the exact instant an alert arrived.
- The primary question is the change in acceptable edits on the **same** recordings. No speech model is trained, no gate is reset and no sensitivity is selected. These are simulations and automatic phone estimates. A listener may infer the intended word from a single sound plus the sentence. The next validation would be blinded listening, including similar-sounding clean words and speakers whose accents differ from the alignment model.

For comparison apply the same edit and scoring rule to the existing Direct and spelling-only streams and the distilled CPU detector. Use the reported compute times for each. The common word detector is frozen at its original 500 ms operating point.

## Independent recognizer check

For the 4-bit Staged + text setting only, take clips with exactly one timed target and one matching alert. For hypothetical playback delays of 99 and 250 ms, simulate a tone in the same window as above on those where the new criterion adds credit. Compare what the independent offline recognizer reports on the source and that edit. Separately break down the 500 ms check for the existing two settings by the same single-target, single-alert rule. Use only reference occurrences recognizable in the source in the denominator of each before/after comparison. The offline recognizer may guess from context or miss intelligible words. This is a check for recognizability by that model only.

## What changed

With **250 ms of added playback delay**, allowing only the opening sound changed the 4-bit Staged + text result from **10 to 387 of 938 words (41.3%)**. Of 509 words beginning with /f/, 5 were fully hidden and 212 met the revised rule. For the other 429 words the count rose from 5 to 175. The two /f/ spellings account for 207 of the 377 additional passes. If the exception applied **only** to /f/ and every other word had to be fully covered, the score would be 217/938 (23.1%). This changes how we judge the same edits. It gives no new speed or accuracy to the detector itself.

| Playback delay | Fully covered | Additional partial edits that pass | Total passing | Pass rate | Initial /f/ subset | Earliest possible edit with the same alerts¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 99 ms | 1 | 6 | 7 | 0.7% | 1 / 509 | 17 |
| 100 ms | 1 | 6 | 7 | 0.7% | 1 / 509 | 19 |
| 250 ms | 10 | 377 | 387 | 41.3% | 212 / 509 | 502 |
| 500 ms | 721 | 18 | 739 | 78.8% | 428 / 509 | 764 |

¹ The last column counts correct alerts arriving by playback of the second sound, using the onset if the boundary is unknown. It assumes perfect timing, an immediate edit and perfect coverage through the end. It includes the measured cost of the detector. This is a limit for these recorded alerts only. The local breakdown is `artifacts/detection/first-sound.json`. See [reproduction steps](DETECTION.md#reproduce-the-opening-sound-check).

At 250 ms the detector signaled 11 words by the **start** deadline. Ten edits covered the entire word. The new rule allows extra time for the first sound to play. Among all 938 words, 387 passed, 347 edits exposed more than the first sound, 185 had no overlap with a matching edit, 15 exposed the ending and 4 partial edits lacked an alignment. The clean speech rate remains **26 alerts in 10.36 hours (2.51/h)**. Rescoring changes no alerts. Shortening the buffer can change their audible length.

### Same rule across detectors

The numbers below count full edits plus edits exposing at most the first sound. The denominator stays at 938. The last column counts false alerts on the same ordinary podcast controls.

| Detector | 99 ms | 250 ms | 500 ms | False alerts/h |
| --- | ---: | ---: | ---: | ---: |
| 4-bit Staged + text | 7 | 387 | 739 | 2.51 |
| FP16 Staged + text | 5 | 296 | 746 | 2.32 |
| 4-bit Blend | 7 | 386 | 728 | 1.93 |
| FP16 Blend | 5 | 293 | 728 | 1.64 |
| 4-bit Direct | 11 | 397 | 798 | 8.40 |
| FP16 Direct | 12 | 316 | 805 | 8.30 |
| 4-bit spelling alone | 0 | 0 | 22 | 0.29 |
| FP16 spelling alone | 0 | 0 | 46 | 0.19 |
| Distilled CPU | 3 | 264 | 355 | 5.99 |

For 250 ms, 4-bit Blend cost one pass relative to Staged + text and made six fewer ordinary false alerts. It would be a useful starting point for a listening test. The gap between weight precisions at this deadline depends heavily on how the player releases blocks.

### Why the counts are sensitive

A 340 ms input decision, 9.48 ms step, 20 ms editing margin and 250 ms delay leave 119.48 ms of speech beyond reach. Rounding up to the next editable block starts the tone 120 ms into the word. At 12.46 ms of computation the first block is **140 ms** into the word. These two costs are the median 4-bit and FP16 step times. In the actual Staged + text replay at 250 ms, 307 4-bit edits began at 120 ms and 170 at 140 ms. For FP16, 478 began at 140 ms. All annotated onsets lie on an 80 ms grid. An apparent gain of this size may shrink when word starts fall at arbitrary points in the stream.

The isolated alignment supplied a first transition for **930/938** words. Four estimates fell outside their word, two had incomplete paths, one had no alignment and one reference extended beyond the recording. The median time from marked onset to the first transition was **110 ms**. The middle half ranged from 70 to 150 ms. Medians were 50 ms for /b/, 60 ms for /d/, 100 and 120 ms for the two /f/ forms, and 130 ms for /ʃ/. A fixed grace period could let part of a vowel through on shorter consonants.

Shifting the estimated boundary 40 ms earlier or later moved the 4-bit Staged + text result from **155 to 560 of 938** at 250 ms (16.5–59.7%), from 3 to 22 at 99 ms and from 735 to 755 at 500 ms. This measures sensitivity to a systematic timing shift. It gives no probability that the correct result lies in this range.

Full-clip alignment yielded usable paths for 312 of 881 clips, with 326 target occurrences. Of the others, 49 had an unknown word, 270 an incomplete path and 250 no valid path. The two estimates met the agreement rule on 263 words. At 250 ms, none of those words were fully covered, 110 passed using the isolated estimate and 112 passed using the clip estimate. At 500 ms, 216 were fully covered and 222 passed with either estimate. These easier-to-align cases are a selected subset with shared sources of error.

A repeat from a fresh process in the original order reproduced all saved timings. Reversing the order while reusing one decoder for the isolated words and another for the complete clips changed 51 of the 938 isolated results. At 250 ms this changed the verdict on 10 words, with the total moving from 387 to 383. At 99 ms one verdict changed, from seven passes to six. The total at 500 ms was unchanged at 739 with no switches. Keep the input order fixed to reproduce this check. The streaming model never sees the aligner or these labels.

## What a second recognizer could still pick out

I replayed the tones locally and fed the recordings to [Parakeet TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) before and after editing. The recognizer was separate from the live detector. It could use the full surrounding clip. The local aggregates in `artifacts/detection/playback-check.json` cover every one of the 881 timed positive clips at 500 ms plus the selected shorter-delay edits. Target class counts on the unedited clips matched the earlier offline run on all 881. The Mac GPU completed this check in 37 batches. The short-delay runs did not change the playback decisions that were being evaluated.

Of the 377 **additional** passes at 250 ms, 333 had exactly one target and one matching beep. Parakeet picked up 328 of those targets in the source and still found 57 after the edit. The other 44 additional passes were outside this single-target, single-alert check. The table counts recoveries of the same target class. Both /f/ words share a class.

| Newly passing edits, 4-bit Staged + text | Clips | Recognized in source | Also recognized after beep | Share still recognized |
| --- | ---: | ---: | ---: | ---: |
| 250 ms, initial /f/ | 177 | 173 | 6 | 3.5% |
| 250 ms, other sounds | 156 | 155 | 51 | 32.9% |
| 250 ms, all | 333 | 328 | 57 | 17.4% |
| 99 ms, all | 6 | 6 | 3 | 50.0% |

The six examples at 99 ms are too few for a reliable percentage. The difference by initial sound at 250 ms is worth testing with people. The non-/f/ group has a different mix of words and speakers, and the two /f/ forms share a label. The estimates can be wrong, and the recognizer can infer a word from neighboring speech. A human might hear a word the recognizer missed, or infer an intended word without hearing it.

At 500 ms, in single-target clips with one matching beep, the 4-bit Staged + text recognizer check recovered 0 of 615 source-recognized targets covered in full, **1 of 15** exposing at most the first sound, and **39 of 65** exposing more of the beginning. Another 14 had an exposed ending and none was recovered. Blend had 0 recoveries among eight source-recognized first-sound cases. These groups differ in difficulty. The [complete 500 ms results](DETECTION_RESULTS.md#how-much-speech-the-edit-covered) include multiple targets and all alerts.

## How I would test this next

Start with a 250 ms playback budget. Report the original strict score alongside the revised rule, split by the first phoneme. Ask listeners to describe which sounds they actually heard before asking them to guess the intended word. Include clean sound-alikes, fully covered controls and clips with more than the first sound exposed. Randomize clip order, conceal the reference and avoid letting one listener hear two versions of a sentence before rating it. Compare with human-checked boundaries on continuous speech from new speakers.

For a live follow-up, keep recent acoustic features and let earlier conversation prepare an edit. Use a quick 10–20 ms acoustic check before committing it. Compare real history to shuffled and cleared history at the same false interruptions per clean hour. Measure whether the tone reaches the second sound in time and stays through the ending. A lower threshold that beeps on ordinary /f/ sounds would defeat the purpose. See the [context proposal](LATENCY.md#how-to-use-the-preceding-conversation).
