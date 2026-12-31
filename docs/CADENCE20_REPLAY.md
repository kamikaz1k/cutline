# Replaying the 20 ms detection experiment

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

[Results](CADENCE20.md) · [Scoring plan](CADENCE20_PROTOCOL.md) · [Earlier 80 ms study](NEMOTRON_FINETUNE.md)

Run in this project on the Mac. The original model, input arrays, training receipts, both checkpoints, development decisions, score traces and PCM checks stay local. All replay commands work without Modal credentials. Running a new detector on audio needs Metal. Analysis can use the retained scores on CPU.

```sh
export PYTHONPATH=.phonemeenv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
M=../lfm-audio-inference-lab/.venv/bin/python
T=.trainenv/bin/python
R=artifacts/detection/cadence20
```

## Try another recording

Use 16 kHz mono signed 16-bit PCM. This example creates a new file and refuses to replace an existing one. Use `-` for raw little-endian PCM on stdin. The optional prefix check substitutes synthetic future audio and requires the detector's earlier values to be identical. Real-time compute affects these edits. The benchmark stores the measured traces so future system load cannot silently change the reported scores.

```sh
"$M" -Bu -m detection.cadence.listen podcasts/App/Resources/PodcastMix.wav \
  --delay-ms 250 --tier primary --edit-ms 10 --check-prefix --output "$R/try-250.wav"
```

Choose 100, 250 or 500 for playback delay, 10 or 20 for the mute grid, and primary, strict or matched for the validation setting. The 20 ms input cadence and 20 ms safety reserve are fixed. These tools simulate an audio queue. They do not read or change device audio settings.

The 250 ms verification run kept all 815,520 samples. The output either preserved the original value or replaced it with silence. In 10 separate synthetic future substitutions, 1,122 prefix score vectors, 1,122 corresponding input frames and 285 deep context entries were bit-identical to their references. The local check receipt `artifacts/detection/cadence20/step8-pcm-check.json` identifies the development lock and the exact cutoffs.

## Recompute from retained files

```sh
"$T" -B -m detection.cadence.calibrate --seal
"$T" -B -m detection.cadence.evaluate
"$T" -B -m detection.cadence.audit
"$T" -B -m detection.cadence.alignment
"$T" -B -m detection.cadence.offsets
"$T" -B -m detection.cadence.verify
"$T" -B -m detection.cadence.metric_check
"$T" -B -m detection.cadence.provenance
"$T" -B -m detection.cadence.stream mix
"$T" -B -m detection.cadence.stream test
"$T" -B -m detection.cadence.audit --service
"$T" -B -m detection.cadence.continuity
"$T" -B -m detection.cadence.shifted grade
"$T" -B -m detection.cadence.robustness
"$T" -B -m detection.cadence.bird_pairs
"$T" -B -m detection.cadence.export
"$T" -B -m detection.cadence.report
"$T" -B -m detection.cadence.examples
"$T" -B -m detection.cadence.release
```

The first command verifies the existing selection. It will not refit a sealed run. The streaming commands verify the original hashes and replay the measured service traces from disk. An empty stream cache requires the MLX interpreter instead. The separate timing sensitivity analysis replays the measured cost sequences at 12 phase-aligned starting points across the clips, retaining stalls and resetting the queue at each clip. These ranges measure timing sensitivity only.

The alignment audit moves the first phoneme boundaries 40 ms earlier or later, with a separate subset scored using two alignments. The offset and shifted tests answer different questions. The first withholds three in four actions while retaining the same scores. The second changes the actual input signal and recomputes all speech features. Use the completed shifted score cache for CPU grading. To build that cache for a fresh copy with the original lock, run `"$M" -Bu -m detection.cadence.shifted capture` before `shifted grade`. Each shard combines all three additional phases. Checkpoints, thresholds, group membership and the original number of ticks remain fixed. Every clip keeps at least 580 ms of trailing padding after the shift.

The [supplementary paired replay](CADENCE20_EARLYBIRD_CHECK.md) uses adaptive Earlybird at 100 ms. Its score cache is under `$R/bird-offsets`. To build that cache from the original recordings with the same model, run `"$M" -Bu -m detection.cadence.bird_offsets`, then `"$M" -Bu -m detection.cadence.bird_serial` before `bird_pairs`. The first verifies batches against a synthetic prefix test. The second verifies the original serial path on eight clips, measures differences against the previous saved 710,968 scores at the trigger stage and stores serial results for possible triggers on the three new alignments. The CPU scoring command checks the saved hashes before using them.

## Listen and share results privately

The [launcher](../scripts/cadence20.command) uses the same Tailscale owner and iOS peer checks as the existing Cutline player. For a Mac-only preview use the loopback flag instead. The server takes a snapshot of the page on startup. Restart it after rebuilding the page.

```sh
"$T" -B -m detection.cadence.mix --local --port 8773
# Or run the private Tailscale version in a terminal
./scripts/cadence20.command
```

The [private page](LOCAL_DEMOS.md#cadence) and its offline copy at `artifacts/detection/cadence20/story.html` contain explicit speech. The 51-second montage is the retained player recording. The other eight excerpts are selected from the separate clip replay. The selection skips the montage, takes a two-second window around a single target or control edit and prefers different linked groups. It chooses one win and one loss at each delay and two ordinary control disagreements at 250 ms. It uses hash order within eligible groups. The 100 ms gain is restricted to the five-case timing illustration. A sample check verifies every original window and edit against the saved files.

The public candidate uses a different build path. `release` rebuilds the private page but packages only the seven [public files](../output/cutline-huggingface/) in `output/cutline-huggingface.zip`. It runs entirely locally. `metric_check` checks the standard-library [scorer](../detection/cadence/metric.py) against every target, extra alert and negative category at both grid sizes. The scorer consumes detector-supplied timestamps and mute end times.

With the final private server running, enable the dashboard link and show the completed numbers using `"$T" -B -m detection.cadence.dashboard --finished --story`. The dashboard contains aggregate numbers. The independent listening page serves a single in-memory response with no upload endpoint.

Start the [dashboard](LOCAL_DEMOS.md#dashboard) with [monitor_podcast.command](../scripts/monitor_podcast.command). The newest results use the finer grid by default. For a historical comparison open **Archive**. It always uses the original 20 ms cuts, the primary rapid detector and a fixed set of nine rows. The first Earlybird row uses one rule across delays. Its ordinary count is recovered from the recorded rate and exact duration, subject to an integer check. The archive checks that all five counts for the chosen historical leader match the corresponding source study. The two tuned rows are sensitivity choices for a single earlier model.

To save a private offline dashboard, run `"$T" -B -m scripts.nv_dashboard --snapshot "$R/dashboard.html"` after the page build. Keep it beside `story.html` so that **Story** and **Listen** work without either server. The buttons never start playback automatically. Links to standalone older experiments still use their original Tailscale services.


## How the experiment was built

Use the previous [Nemotron files](NEMOTRON_FINETUNE_REPLAY.md) for the manifest, training labels, untouched 80 ms features and calibration receipts. Each 20 ms cache record is 1,024 int8 values and 32 half-precision scales. The scales depend only on the current tick. Treat these features as speech data. Do not publish the private artifact tree.

1. Run `"$M" -Bu -m detection.cadence.prepare train`, then `dev` and `test` in turn. The latter two contain no training events. The script checks phase zero against each earlier input shard and substitutes synthetic future audio to check all phases.
2. The [host client](../scripts/cadence_modal.py) used the existing private SDK environment and a temporary profile. The upload verified the training index, 121 training shards, the original public model and one training-only numerical reference. The worker zip contains a short explicit list of source files and no project directory. Its manifest and recorded hashes live in the run folder.
3. A single H100 computed cached features, trained the [classifier](../detection/cadence/task.py) for five epochs and then jointly updated all 24 speech blocks for seven. The [worker](../detection/cadence/fit.py) used PyTorch 2.8.0, NumPy 2.2.6, seed 20619, bf16 autocast and AdamW. The checkpoints include every encoder block and head in plain arrays. Local retrieval checked SHA-256 for both exports. The original volume is disposable. A second training run needs its own path and volume to avoid replacing the original.
4. Run `"$M" -Bu -m detection.cadence.predict dev all --rest 0.055 --limit 3840`. It skips already verified completed runs. The first checkpoint can be checked while the second finishes. `"$T" -Bu -m detection.cadence.calibrate step8 step12 --seal` selects on development and records the checksums of the settings, code, protocol and earlier comparisons. Never remove this lock to try more thresholds on these test labels.
5. Run `"$M" -Bu -m detection.cadence.predict test all --rest 0.055 --limit 3840`, then follow the scoring section. Every stored prediction includes the model hash and an input index reference. A future replay should create a separate results directory if it changes any underlying signal, labels, clock or processing assumptions.
6. Run the uninterrupted stream using `"$M" -Bu -m detection.cadence.stream mix` and `"$M" -Bu -m detection.cadence.stream test` with a fresh destination for new measurements. The reader consumes one 320-sample block at a time. Timing includes input processing, the cached encoder, classifier and selected alert gates. It excludes warmup, intentional pauses, output device scheduling, disk writes and the separate PCM editor check. The queue uses the true input clock and each measured service duration. Every output sample is compared with the scored edits.

The 80 ms controls still compute the 20 ms representation. The recalibrated control chooses its checkpoint, scores and thresholds from the same development sweep but takes alerts, smoothing input and extension decisions every fourth update. The fixed control keeps the faster model's rules and smoothing history and allows action on only every fourth tick. The offset analysis repeats the latter with each of the four possible phase choices. It is diagnostic and does not select a phase for deployment.

## Checks

```sh
"$T" -B -m pytest -q -p no:cacheprovider detection/tests
node --test matchbox/tests/dashboard.test.js
node --check detection/cadence/compare.js
node --check detection/cadence/listening.js
node --check detection/cadence/trial.js
node scripts/cadence_verify_player.cjs
"$T" -B output/cutline-huggingface/space/metric.py
```

