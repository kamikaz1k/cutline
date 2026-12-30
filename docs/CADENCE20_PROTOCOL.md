# Does checking every 20 ms help?

Locked plan for the December 28–29 experiment. Previous results are known. The primary question is whether we can beat the best previous **on-time** counts without exceeding either previous false-alert count. A second question is how much of any difference comes from allowing more frequent decisions.

## What counts as a save

Keep the same five classes, class-aware one-to-one pairing and word timing as [the previous run](NEMOTRON_FINETUNE_PROTOCOL.md). The mute attributable to the paired alert must reach back at least to the end of the first sound and continue through the last sample of the word. An early alert that stops too soon fails. Require full coverage for the eight targets without a phone boundary. Use 20 ms of playback safety and a 720 ms same-class cooldown. Give no credit for an unrelated nearby alert incidentally muting the word. Also measure the union of all edits, whole words muted, fully audible words, residual speech after the first sound, and collateral muting.

Count every false alert **before** merging in ordinary speech and in a separate challenge set of clean soundalikes. Both counts must stay at or below the corresponding old row. Report unmatched alerts on target clips separately, including whether the stricter three-count requirement passes. Unaligned targets are not clean controls. Flag wins based only on the sensitivity settings as exploratory. Do not pick thresholds based on test performance.

| Delay | Original 20 ms editing benchmark | On time | Ordinary / similar | Best with finer 10 ms editing | On time | Ordinary / similar |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| 100 ms | Adaptive Earlybird | 94 | 26 / 9 | Adaptive Earlybird | 102 | 26 / 9 |
| 250 ms | Direct second head | 589 | 31 / 15 | Tuned Nemotron, matched | 597 | 22 / 8 |
| 500 ms | Staged Nemotron | 739 | 26 / 13 | Staged Nemotron | 741 | 26 / 13 |

The 10 ms editing comparison uses the strongest existing numbers, including the exploratory 597. Report both tables. The decision clock and the precision of the audio cut are separate controls. Neither changes the stated playback delay. Also compare with the previous 80 ms tuned Nemotron at matched settings even where it exceeded a limit.

## Inputs and training

Reuse 30,768 NaturalVoices training clips with 8,268 timed word occurrences. Four phases of the same frozen causal convolutional front end expose newly arrived speech every 20 ms. Scales for the int8 cache use only 32 channels of the current frame. The first eight pretrained blocks maintain four independent histories, one for each phase. Only the phase at 20, 100, 180 ms and so on passes through the remaining 16 blocks. The new classifier combines the fresh layer-eight signal with the latest available layer 12, 16, 20 and 24 outputs. The 15 training targets emphasize early cues and decision deadlines. Alignments are labels during training and scoring only.

One private Modal GPU trains the head for five epochs then updates all 24 speech blocks and the head together for seven. Only numerical training features, timing and class labels, training checks, public weights and code go to Modal. Retain local copies and remove the temporary volume. Use the two checkpoints at epochs 8 and 12. Cache front-end features locally for development and test independently. Do not run the new classifier on test until the development decision file is sealed.

## Controls and selection

Use the same 9,196 development clips to select one rule for each delay, cadence and operating point. Use the [previous development objective](../detection/nemotune/calibration.py) and score combinations, two smoothing settings, class-two penalty and either fixed or evidence-based mute extension. Apply the cooldown in milliseconds. Check that vectorized and incremental decisions agree. Set thresholds to satisfy these development alert ceilings separately.

| Delay | Strict | Primary | Matched sensitivity |
| --- | ---: | ---: | ---: |
| 100 ms | 9 / 3 | 14 / 5 | 20 / 7 |
| 250 ms | 10 / 4 | 16 / 6 | 21 / 9 |
| 500 ms | 9 / 4 | 14 / 7 | 20 / 9 |

For the 80 ms control, allow alerts and end updates only every fourth tick, calibrating independently with the same development limits. Also thin the selected 20 ms rule to the original decision times without changing the 20 ms smoothing history, checkpoint or threshold. The latter isolates opportunities to act, and can reduce the number of alerts. Neither control reduces the cost of computing the two-rate representation. Report the gains and losses for individual paired words, with paired 95% intervals from 5,000 resamples of linked speaker/recording groups. These intervals do not account for repeated use of this benchmark.

## Timing and validation

For selection use 16 ms service for full updates and 8 ms for intermediate updates. In the primary replay charge the same archived full-precision per-input service trace plus 1 ms used in the prior study for full updates. Estimate 8 ms for intermediate updates. Carry outstanding processing into subsequent ticks, resetting only at clip boundaries. Include a common 8 ms service comparison, sensitivity to slower updates, and real, sequential inference on the existing uninterrupted excerpt stream. Keep service assumptions explicit. These are not iPhone measurements.

Replay all 10,610 previously used test clips, including 938 timed targets, 10.357 h ordinary speech and 1.875 h soundalikes. Replay the same excerpt montage separately without resetting at clip boundaries. No extra training, threshold sweep or checkpoint choice after the lock. Do not treat repeated, automatically aligned clips as independent confirmation. A new set of longer, manually checked episodes is required for a release claim.

