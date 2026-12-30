# Recovery on the same incoming audio

28 December 2026 · [Motivation and original controls](RESEARCH_IDEAS.md) · [Baseline protocol](EARLYBIRD_LOCAL_PROTOCOL.md)

## Decision

Can a second classifier reduce the number of **completely audible** targets at 100, 250 and 500 ms without more false alerts? The main comparison is with the adaptive Earlybird profile at the same delay. Also compare against the original staged Nemotron system. Report the two control groups independently. Count any increase in either group as a budget failure for that comparison. This is a point-estimate test on a reused benchmark. It does not establish equivalence on new shows.

Measure the following separately.

- Count each timed occurrence with no correct-class alert, and each that a matching alert covers through the end, with and without the first sound allowed. If alignment failed, require the whole word. The original one-to-one matching and same-class cooldown still apply.
- For the actual union of edits, distinguish completely audible words, partial edits, only the first sound exposed and complete mutes. Count previous complete misses rescued, how many through the end, and new misses. Report all seconds exposed past the first sound. Incidental overlap does not earn a correct detection.
- Count ordinary alerts and similar-sounding alerts separately, per hour as well as in total. Also record unmatched alerts inside timed positive clips, muted audio outside annotated spans, and time removed from both control groups. An equal number of alerts need not remove equal time.
- Check the same three decisions at a common 8 ms service time and with measured costs. Archive both. Resample paired results by recording and by connected components of the known recording and speaker links. Do not treat each word as statistically independent.

## What changes during training

No development or test audio, features, labels, transcripts or identifiers are inputs to the worker. The [training pack](../detection/recovery/pack.py) uses 30,768 training excerpts only, with 8,268 timed targets. The 80 ms clock has one original phase and one varied phase per clip. Each observation is 1,920 quantized activations from the unadapted encoder, 112 new measurements from four closed 20 ms frames, and numerical supervision. The [spectral branch](../detection/recovery/spectrum.py) uses centered log mel energies, level, sign changes, tilt and flatness. The first update sees only available samples with left padding. Nothing is centered across time. These features are speech-derived and are handled as private data.

Use a single Modal worker. Run a generated-input check and time two disposable passes of the previous classifier configuration for speed comparison. Drop its weights. Use three independent replicas of the pretrained-feature detector, each fitted on two folds. Preserve connected groups, including the large linked set, and both versions of a clip. Compute normalization only from the corresponding fit rows. No teacher labels or full-data classifier weights enter the held-out predictions. Use epoch nine on the original 12-epoch schedule for each replica, fixed before training. Each writes 40 margins per update only on the remaining fold. The timing comparison does not enter any subsequent model.

Fit the five variants in [model.py](../detection/recovery/model.py) to the same 12-epoch schedule, order, seed, labels, architecture and hidden size. Compare prediction history alone, history plus spectra, history plus speech layers, all three inputs, and a separate direct head using only the speech layers. Disabled columns have zero gain. The effective number of active inputs differs. The direct head controls for extra classifier capacity and uses no out-of-fold scores as inputs. Loss includes the original eight time windows plus four additional intervals for recovery, earlier recognition, endpoints and the allowed opening. Give similar-sounding negatives 1.75 times the sample weight. No true word timing, clip kind or future activations reach the network at inference. Checkpoints at 6, 9 and 12 epochs are eligible on development.

The deployed primary remains [run 5](../models/detection/earlybird-pilot/detector.json), with two adapted speech layers. The out-of-fold replicas use frozen stock features, so their score distributions can differ from that primary. This avoids training a new encoder on the Mac or sending raw recordings to Modal. The score jitter, independent calibration and held-out comparison check this approximation. They cannot eliminate it.

## Selection and replay

Use 9,196 development clips to select all settings. The main combined stream may produce at most 20 ordinary alerts and at most the smaller of nine and the adaptive profile's similar-sounding count. Also report a more conservative 12 and five setting to check robustness, plus a purely additive route with no extra ordinary or similar alerts on development. Keep all settings fixed on test. Use separate results for a simple threshold change and for the direct head. Avoid a threshold chosen from a test false-positive curve.

Retain the original editor, active-word extensions, 720 ms cooldown, 20 ms safety margin and 20 ms playback grid. The second classifier can use the last 15 updates of scores or taps including the current update. Score immediately and study waiting one further 80 ms before committing to ambiguous candidates. A delayed decision spends playback budget. A trigger cannot edit audio that already played.

Recompute only the frozen first stage on test while the worker is training. Confirm each original adaptive alert sequence at each delay before using the new cache. The test set is the same 10,610 clips with 938 timed words already used in the [local study](EARLYBIRD_LOCAL.md). It is suitable for paired comparisons. A future confirmatory study needs new shows and manual boundary checks.

## Implementation record

The main development sweep considered 7,047 correlated settings. For each one, control counts were measured after the class cooldown. Every development pick used the same utility. Subtract the untouched count from 0.70 times through-end coverage. Charge one unit per 500 ms of speech heard past the opening, 2,500 ms of collateral edits in positive clips and 1,500 ms of removed controls. Subtract 0.40 per unmatched positive-clip alert. See [calibration](../detection/recovery/calibrate.py) for tiebreaks and the [selection file](../artifacts/detection/earlybird-recovery/lock.json) for the 16 configurations per delay. The checksums include the selection program, scoring and inference code, development feature receipt, primary checkpoint and 15 candidate heads.

| Delay | Main head | Second-stage score weight | Class 2 penalty | Ordinary / similar limits | Observed on development |
| --- | --- | ---: | ---: | ---: | ---: |
| 100 ms | Scores and encoder taps, epoch 12 | 0.50 | 1 | 20 / 8 | 18 / 8 |
| 250 ms | All inputs, epoch 12 | 0.50 | 1 | 20 / 9 | 18 / 9 |
| 500 ms | All inputs, epoch 12 | 0.25 | 2 | 20 / 9 | 20 / 8 |

The class 2 penalty is applied to the combined score before choosing a class. It addresses a concentration of development false alarms on that class. The other operating points use the previous adaptive counts as their limits, stricter limits of 12 and five, or a second route above both negative maxima while retaining the primary threshold. The extra route preserves the original candidates before the joint cooldown. A new earlier trigger can suppress a later one. The verifier runs at every tick and can produce its own candidates. Both scores use only samples already available. There is no scan into a future block.

### Excluded-fold check

Each excluded-fold model uses 674,928 parameters. These diagnostic counts use the original clock and a fixed margin of two on the third output window before cooldown. They measure frames, not word recall. All folds contributed to the second classifier. The number of independent groups in the first fold is particularly small.

| Excluded fold | Training clips | Held-out clips | Timed targets | Positive frames with the right class | Ordinary / similar alert frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 19,175 | 11,593 | 2,475 | 5,946 / 7,425 | 171 / 155 |
| 1 | 21,192 | 9,576 | 2,897 | 7,050 / 8,691 | 135 / 108 |
| 2 | 21,169 | 9,599 | 2,896 | 7,036 / 8,686 | 139 / 84 |

The new 652,712-parameter verifier consumes the full training set, including ordinary and near-sounding controls. It receives dense supervision for all timed words and four additional intervals. It learns from the first-stage predictions with their errors. Training does not restrict examples to a precomputed list of missed words. The resulting gate can trade an existing hit for a new one, which is why the paired accounting counts losses.

### Timing and supplementary comparisons

The primary playback analysis adds the per-tick CPU head time and 1 ms for feature extraction and the gate to each archived Earlybird service time. It recomputes the serial queue. The [single-step check](../artifacts/detection/earlybird-recovery/timing.json) compares the incremental gate with the replay over 4,608 clip/profile pairs across 128 development clips. The largest 99th percentile for overhead beyond the head across the ten variants was 0.921 ms. Individual updates can exceed the 1 ms allowance. An additional 8 ms common service-time comparison evaluates all detectors on the same clock. These results simulate the effect of measured costs. They do not measure speaker output latency. The [one-block playback check](../detection/recovery/stream.py) runs both stages together on the podcast mix.

The independent [layer study](EARLYBIRD_FEATURES.md) uses one original clock and a constant 240 ms post-trigger hold. Its 189 development trials choose among three score windows and three class penalties per feature set and delay. The seven preselected models were calibrated independently and frozen in a [separate file](../artifacts/detection/earlybird-recovery/probe/lock.json) before test scoring. No layer result changes the main classifier.

The uninterrupted 116-target stream uses a 3 s silence tail to collect late decisions. The 51 s phone comparison uses 12 of the excerpts. Both are supplementary playback checks. Neither provides an independent test set. See the [replay instructions](EARLYBIRD_RECOVERY_REPLAY.md) for commands.
