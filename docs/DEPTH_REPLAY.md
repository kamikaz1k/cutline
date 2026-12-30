# Replaying the Nemotron depth experiment

[Protocol](DEPTH_PROTOCOL.md) · [Clock](DEPTH_TIMING.md) · [Speech checks](DEPTH_VALIDATION.md) · [Precision check](DEPTH_PRECISION.md)

## What is saved

The Mac retains the inputs, weights, reports and primary test scores. The [recovery guide](../backups/README.md) covers the archived scores. The Mac uses a sibling MLX environment for inference. Paths below are relative to the project root. Keep the earlier cadence, teacher, podcast and fresh-speech data alongside this run.

| Item | Location |
| --- | --- |
| Training labels, inputs and manifests | `artifacts/detection/cadence20/train/` |
| Time-aligned teacher scores | `artifacts/detection/depth/targets/` and `teachers.json` in its parent |
| Local receipts and archived GPU code | `artifacts/detection/depth/run.json` names the folder containing `worker.zip`, `worker.json`, `local.json` and `progress.jsonl` |
| Weights before dense-layer quantization | The same folder contains 92 NumPy files across the eight checkpoints. Saved encoder arrays are FP16 and classifier arrays are FP32. Optimizer state was not exported. |
| Self-contained detector weights and metadata | `models/detection/nemotron-depth/` holds paired SafeTensors and JSON files. `locked-w4.json` and `locked-w16.json` index the files, hashes and all operating settings. |
| Training-free verification records | `artifacts/detection/depth/w4/` and `w16/` hold calibration results, `selection.json`, its SHA-256, comparison tables and per-clip decisions. |
| Score streams | The private prediction archive holds 360 development and 210 secondary test files under `w4/`. Their checksum records remain local. The FP16 control keeps checksums, choices and scored edits. Its per-tick arrays use temporary scratch space. |
| Additional checks | `artifacts/detection/depth/validation/` contains shared acoustic inputs, decisions and a summary. `w4/stream/` holds active service times for the listening mix. |

A name such as `d12-e08-w4` means twelve retained encoder layers, the end of the eighth training pass, and 4-bit groups of 64 dense weights. The first five passes changed only the detection head. Pass eight includes three full passes of joint training and pass twelve includes seven. A file ending in `-half` uses FP16 storage for the classifier, widened at load. Use the matching file and JSON as a pair. No teacher or speech decoder runs in the student path.

## Verify and read the results

The saved run uses the project's Python 3.11 environment and the sibling MLX environment on this Mac. Run commands with assertions enabled. This block verifies receipts, model choices and reports without scheduling any remote work. The [timing reader](../detection/depth/times.py) checks the saved traces in the same MLX environment used for collection. NumPy 2.5.1 there and 2.2.6 in the training environment differed by less than a picosecond when adding the 25,216 teacher timings. Reading the integer nanosecond records in the original environment preserves exact verification.

```sh
export PYTHONPATH=src:.phonemeenv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.trainenv/bin/python -B -m detection.depth.audit
.trainenv/bin/python -B -m detection.depth.evaluate verify
.trainenv/bin/python -B -m detection.depth.evaluate verify --bits 16
.trainenv/bin/python -B -m scripts.depth_misses --check
.trainenv/bin/python -B -m detection.depth.report --check
.trainenv/bin/python -B -m scripts.depth_tables --check
.trainenv/bin/python -B -m scripts.depth_graph --check
.trainenv/bin/python -B -m detection.depth.listen check
.trainenv/bin/python -B -m pytest -q tests detection/tests matchbox/tests
node tests/depth_dashboard.cjs
node tests/depth_listen.cjs
```

The two comparison CSVs include every checkpoint and sensitivity. Filter `chosen_for_depth` to true, `tier` to primary and `half_head` to false for the four official rows per delay. `development_pick` marks the preferred size at each delay before testing. `one_checkpoint_pick` marks the separate checkpoint chosen across delays. The `match` and `retain_95` flags include both control limits. Compare `bytes` with `reference_bytes` separately when assessing a storage saving. The more conservative `within_if_also_count_unmatched` flag additionally requires no increase on positive clips.

## Repeat or resume local inference

For a full replay of the original 4-bit sweep after cleanup, restore the historical arrays first. The inference runner treats an existing completion record as a finished prediction run. Use a signed-in environment with `huggingface_hub`. Reading the saved reports and comparing the primary choices requires no download.

```sh
HF_HUB_OFFLINE=0 python3 scripts/restore_cutline.py predictions --prefix artifacts/detection/depth/w4 --restore
```

Each command below reuses the saved training receipts. The local wrapper runs one process at a time with a small rest between batches. Existing valid artifacts are checked and reused. A full replay is easiest in a separate project copy with the source data and training receipts, and empty output directories for the comparison being repeated. Do not replace an old selection file to try a new threshold.

```sh
.trainenv/bin/python -B -m detection.depth.controls
./scripts/depth_infer.command dev
../lfm-audio-inference-lab/.venv/bin/python -B -m detection.depth.blocks held other mfa ordinary confusable long
./scripts/depth_checks.command benchmark speed validation precision smallest profile
.trainenv/bin/python -B -m scripts.depth_misses
.trainenv/bin/python -B -m scripts.depth_tables
.trainenv/bin/python -B -m scripts.depth_graph
.trainenv/bin/python -B -m detection.depth.listen build
.trainenv/bin/python -B -m detection.depth.cards
```

The test runner locks 72 choices from 4,320 development settings before any student test inference. It checks all eight snapshots, including sensitivity to the smaller classifier on six layers. Participant selection, teacher outputs, clock assumptions, program files and weight metadata contribute to the verification checks. Secondary validation uses the existing reference playlists. The `smallest` step tests the six-layer classifier files and the later six-layer checkpoint selected for the most restrictive 100 ms rule. The [91-clip speed check](DEPTH_RUNTIME.md) stores per-update timings in `w4/profile/`. These extra results are separate from primary validation. The replay runner needs the archived earlier timing and teacher files to reproduce comparisons.

## Hear the differences

The [local player](../artifacts/detection/depth/listen.html) works offline on the Mac. It contains explicit speech. The [restart script](../scripts/depth_listen.command) opens the same page on the private Tailscale address at port 8774. It allows the Mac and the same account’s iOS peers. The server sends one static page. No audio capture or training is involved.

Each student processes the 51-second recording once in 20 ms updates with the same inputs used for speed measurement. Select a delay, a model and one of the three alert settings. The six-layer option also has a smaller classifier file. All use the same 8 ms processing charge, 20 ms reserve and 10 ms edit grid for listening. The reference keeps its primary rule. The half-second reference reuses Original’s saved stream of decisions. Other delays use the Tuned 20 ms stream. The player keeps the current time on model changes and can loop one of twelve excerpts. Eight marked words and four clean excerpts illustrate the cuts. The displayed main benchmark uses the full 938 words and the historical processing costs.

Open [excerpt 4](LOCAL_DEMOS.md#depth-comparison) or [excerpt 5](LOCAL_DEMOS.md#depth-comparison) and press Play to repeat that excerpt. The URL fragment selects the lookahead in milliseconds, the rule (`primary`, `strict` or `guard`) and an optional 1-based excerpt number. The last field enables looping. Links never start sound automatically.

The generator checks every computed audio edit against the streaming PCM editor. The JavaScript test compares all 54 selections and the unfiltered recording sample for sample, without playing sound. Some settings produce identical sound. Only the recording and small edit lists are embedded. The local index records exact hashes in `artifacts/detection/depth/listening.json`. After publishing local dashboard data with `detection.depth.cards`, run `node tests/depth_dashboard.cjs --saved` to compare every preview and alert setting against the saved reports and player.

## Use one saved detector

For local streaming, `detection.depth.stream.detector(file, rules)` takes the exact weight path and a map of lookahead in milliseconds to one locked policy per delay. Instantiate `detection.cadence.realtime.Detector(*setup)` once per continuous stream. Each `push` consumes 320 mono float32 samples at 16 kHz. A trigger is an irrevocable class and a time on the stream clock. Never replay future samples to revise a decision. Apply the matching editor and extension rule when converting triggers into mutes. Reset all state on a seek.

These are local MLX research exports. The app has a different runtime and binary format. A phone port will need fresh parity, memory, speed, background and energy measurements before release.

## Cloud provenance

The single Modal job ran the archived worker from `scripts/depth_modal.py`. The transfer included the public starting weights, training-only numerical inputs and teacher scores, labels and verification material. All tests and raw speech stayed local. A new cloud job would require a separate run identity and billing. It is unnecessary to replay the existing models.
