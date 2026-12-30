# Replay the Nemotron fine-tuning experiment

[Results](NEMOTRON_FINETUNE.md) · [All measurements](NEMOTRON_FINETUNE_TABLES.md) · [Frozen protocol](NEMOTRON_FINETUNE_PROTOCOL.md)

The retained files allow offline evaluation. Run from the project root on this Mac. MLX handles the speech model. The scoring environment supplies the original alignment and data dependencies. The MLX commands need access to Metal.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
M=../lfm-audio-inference-lab/.venv/bin/python
T=.trainenv/bin/python
R=artifacts/detection/nemotron-finetune
```

## Listen

[Open the 51-second mix on Tailscale](LOCAL_DEMOS.md#tuned-nemotron). It contains explicit speech. Select **Prior** to hear the previous best at the current delay or **Tuned** for the new detector. **Nemotron** always plays the older staged speech and text method. **Compare with** changes the third button. The jump buttons show which excerpts changed and how much more or less audio is muted. They also flag timing shifts that leave the duration unchanged.

**Tuned alerts** selects a rule locked on development data. Primary is the main test. Strict and Previous matched are sensitivity checks. The latter and Adaptive limits selected exactly the same tuned rules at all three delays. These renders use measured Mac inference times. Playback changes do not run inference on the phone.

To regenerate and serve the page if the server is stopped, run

```sh
PYTHONPATH=.phonemeenv "$T" -B -m detection.bird_player --tuned
"$T" -B -m listening.serve --tuned
```

Only the host’s Tailscale address and same-owner iOS peers can request this page. The server serves one immutable, self-contained comparison. It cannot upload a file or launch the model. The [local HTML](../artifacts/detection/nemotron-finetune/continuous/listen.html) embeds the audio. Keep this file private.

## Inspect selected disagreements locally

The private [47.58-second review](../artifacts/detection/nemotron-finetune/review/index.html) is a separate offline file on this Mac. At a fixed 250 ms delay, compare Original, Prior, 20 ms and 10 ms. The last two buttons use exactly the same matched Nemotron detections. Only the mute start grid changes.

The [selection script](../detection/nemotune/review.py) uses a stable hash order and favors different speaker groups. The 12 excerpts cover two timing-only gains, two wins for each system, and three newly triggered and three avoided false alerts. The labels reflect the automatic annotations. These examples deliberately overrepresent disagreements. Each source clip was scored separately before the excerpts were joined. No raw audio from this review is served by the Tailscale player.

```sh
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.review
```

## Process a new recording

The [streaming command](../detection/nemotune/listen.py) reads 16 kHz mono PCM16 WAV or little-endian raw samples on standard input. It emits JSON alerts as audio arrives. Use an unused destination for the optional edited WAV. The first call warms the model on silence and resets state.

```sh
"$M" -B -m detection.nemotune.listen podcasts/App/Resources/PodcastMix.wav \
  --delay-ms 250 --output "$R/listening-example.wav"
```

Use `--delay-ms 100`, `250` or `500` and `--tier primary`, `strict`, `matched` or `adaptive`. The reader shifts the first decision to 20 ms. Every subsequent decision consumes another 80 ms. The [editor](../detection/bird_edit.py) charges the observed compute time and any serial backlog, protects a 20 ms margin, rounds edits to a 20 ms grid and extends a mute only while it can still be joined. The application prints the arrival tick and processing time for each alert. Results on a busy computer can differ at grid boundaries.

The optional 10 ms edit experiment keeps the classifier at 80 ms and the safety guard at 20 ms. It allows silence to start at the midpoint of a 20 ms block. Use the following command for the specific 250 ms hypothesis. The default editor and the phone comparison retain the original 20 ms grid.

```sh
"$M" -B -m detection.nemotune.listen podcasts/App/Resources/PodcastMix.wav \
  --delay-ms 250 --tier matched --edit-ms 10 --check-prefix --output "$R/my-matched-10ms.wav"
```

The optional [prefix check](../detection/nemotune/prefix.py) changes the future audio after eight cutoffs on a synthetic signal. It requires bit-identical earlier outputs at the subsampler, all four encoder layers read by the classifier and the final scores. It also checks that later scores do change. The test runs before the input file is processed.

## Rescore the exact experiment

The [selection](../artifacts/detection/nemotron-finetune/selection.json) fixes the four checkpoints, development rules, run receipt and hashes of the scoring code. Its [checksum](../artifacts/detection/nemotron-finetune/selection.sha256) protects against accidental changes. The local archive contains all inputs, per-clip predictions, both tuned checkpoints and both frozen heads. Existing predictions and continuous traces are reused by hash. No further GPU rental or training is needed.

```sh
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.evaluate
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.audit
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.precision
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.prior_grid
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.stream all --grade-only
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.grid_stream mix
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.grid_stream test
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.timing
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.report
PYTHONPATH=.phonemeenv "$T" -B -m detection.bird_player --tuned
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.dashboard --done --player
```

To rebuild missing prediction shards from local checkpoints, run the corresponding MLX steps before scoring. Calibration returns the existing selection if present. A different training or calibration experiment needs a separate experiment directory so it cannot overwrite the locked record.

If only the receipts remain for the frozen development cache, restore its 36 files first. The [restore tool](../backups/README.md) uses a 1,344-frame batch budget for this pass and checks every file against the original. The later classifier runs use 2,048 frames. Switching the frozen pass to that larger budget changes some float16 values in the last batch of a shard.

```sh
"$M" -B scripts/restore_cutline.py stock --restore
"$M" -B -m detection.nemotune.predict dev all --limit 2048 --rest 0.045
PYTHONPATH=.phonemeenv "$T" -B -m detection.nemotune.calibration --seal
"$M" -B -m detection.nemotune.predict test all --limit 2048 --rest 0.04
"$M" -B -m detection.nemotune.stream all --rest 0.025
```

A 3-second silence after the final sample flushes the evaluation stream. There is no state reset between excerpts. The shorter real-time file reader flushes 800 ms, which already exceeds all three playback delays. The stream audit compares every emitted PCM sample with an independent rendering of the scored edits. It checks the one-frame classifier against the batch classifier and compares all alert sequences.

## What the cloud run used

The [preparation step](../detection/nemotune/prepare.py) cached the frozen causal subsampler output for each partition. The [Modal client](../scripts/nemotron_modal.py) allowed the public model, numeric training features, labels, numerical checks on four training examples and the worker source. Derived features can retain recognizable speech. Treat the feature files as private. The development and test partitions, transcripts, raw recordings and clip IDs stayed local.

The [worker](../detection/nemotune/fit.py) used PyTorch 2.8.0 and NumPy 2.2.6 under Python 3.11 with mixed BF16 compute. It started from the local [NVIDIA Nemotron 3.5 streaming model](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) conversion. Every epoch used 427 length-bucketed batches with a deterministic shuffle. Seed 12406. The checkpoint at epoch five supplied identical classifier and optimizer state to the two continuations.

- [Worker receipt](../artifacts/detection/nemotron-finetune/run-cb394b86a45819/worker.json) includes per-epoch loss, runtime, changes in all 24 attention query matrices and the exported weight hashes.
- [Batch log](../artifacts/detection/nemotron-finetune/run-cb394b86a45819/progress.jsonl) records both training branches. The tuned phase restarts its displayed epoch count at one. Its seven epochs correspond to total epochs 6 through 12.
- [Billing](../artifacts/detection/nemotron-finetune/billing.json) covers just this app. [Transfer receipt](../artifacts/detection/nemotron-finetune/transfer.json) covers the staged input files.
- [Detailed results](../artifacts/detection/nemotron-finetune/results/comparison.json) include the baselines, all presets and paired changes. Adjacent files record each word, alert and edit.
- [Audit](../artifacts/detection/nemotron-finetune/results/audit.json) records partition checks, false-alert changes by clip, fixed-cost sensitivity and the same-word subset.
- [Continuous replay](../artifacts/detection/nemotron-finetune/continuous/test-scores.json) keeps timing, queue and edit checks. The [short mix](../artifacts/detection/nemotron-finetune/continuous/mix-scores.json) has the same format.
- [Finer mute starts](../artifacts/detection/nemotron-finetune/results/edit-precision.json) and the [25 historical systems](../artifacts/detection/nemotron-finetune/results/prior-grid.json) cover the exploratory comparison. The [10 ms playback verification](../artifacts/detection/nemotron-finetune/continuous/test-grid.json) checks the same control and target excerpts.
- [Processing sensitivity](../artifacts/detection/nemotron-finetune/results/timing-250.json) applies each of 14,499 six-step timing windows from the Mac to each 250 ms matched alert on the original clips. The [calculation](../detection/nemotune/timing.py) accounts for the initial mute and each opportunity to extend it. These simulated averages assume speech and compute load are independent. The original run with detector-specific timings remains the primary comparison.

The model and data remain local. The remote staging volume and temporary CLI profile were removed. The original deployment and earlier listening pages remain available independently.
