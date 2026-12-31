# Cutline · podcast training on Apple silicon

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

This experiment keeps the [first player](../apple/README.md) intact and adds a second small detector. The player consumes audio from a file or a cooperating PCM source. The research question is whether transfer learning on recorded podcast speech improves the chance of hiding the entire word within a half-second playback buffer.

Numbered notes give [local file paths](LOCAL_DEMOS.md#research-files) for the original research Mac.

[Results and limits](PODCAST_RESULTS.md) · [Evaluation protocol](PODCAST_PROTOCOL.md) · [Recording overlap audit](PODCAST_SPLIT_AUDIT.md) · [Base model and initial datasets](MATCHBOX.md)

On the original research Mac, unzip `artifacts/matchbox/Cutline-Podcasts.zip` and open the enclosed Xcode project. Its bundle ID differs from the original player's. The [two local examples](PODCAST_RESULTS.md#listen-to-the-example) contain explicit speech. For a player that builds from public files, see [Cutline Pods](../podcasts/README.md#build-and-install). The original Cutline Lab project has a prerecorded file player, a streaming implementation for a cooperating PCM source and a Core ML model. It does not provide a system-wide iOS filter.

## Reuse the local data

Run commands from the `realtime-audio-censor-poc` project root. This Mac already has the isolated training environment, converted audio and model weights. A repeat training run does not require a download, speech generation, transcription, a cloud GPU or an R2 bucket.

```sh
./scripts/train_podcast.sh full repeat-1
```

Use a different final label on each run. This command refuses to replace a checkpoint. The example creates `models/matchbox/nv-full-repeat-1.pt`, its epoch history in the adjacent JSON file, and live batch progress in `artifacts/matchbox/naturalvoices/progress/`. The recipe named `full` starts at the published NVIDIA encoder. To continue from the original Cutline detector instead, use `warm`. These labels are training recipes, independent of which candidate was selected for the player.

**Optional acceleration for another Matchbox run.** The 29 December cleanup[^file-1] removed 5.91 GB of reproducible files. They comprised the optional 3.84 GB training cache, 1.71 GB of validation scores and 0.37 GB of Xcode products and caches. The source audio, time labels, original split manifests, model checkpoints, result tables, grids and offline snapshots were kept. The directory name `artifacts/matchbox` predates the other models. It also holds the shared NaturalVoices data and live dashboard records.

Basic commands above work without the feature cache. A validation run recomputes any missing scores. To accelerate multiple runs, recreate the optional feature cache below before setting `PREPARED_FEATURES`. The same preparation works for `full`, `warm`, `refine` and `timing`.

The shared store verifies the feature code, data order, file versions, settings and two content hashes. The full recipe omits the final 7,653 extra positive examples. A different lookahead or set of teacher labels needs its own preparation. If any input has changed, run without `PREPARED_FEATURES` or use a new folder. A restored workspace may have new file timestamps or identities.

```sh
folder=artifacts/matchbox/naturalvoices/features-24-v2
PREPARE_FEATURES="$folder" ./scripts/train_podcast.sh warm prep-2
PREPARED_FEATURES="$folder" ./scripts/train_podcast.sh warm fast-2
```

The first command prepares data on CPU and exits before training. This can run alongside another GPU experiment. The second reads the prepared examples. The Metal training path prepares the next CPU batch while the GPU finishes the previous one. Set `PIPELINE_BATCHES=0` to reproduce sequential scheduling. Both preserve batch size, number of model updates, randomization and learning rates. The [microbenchmark](../matchbox/profile_train.py) compares both schedules on identically seeded training-only batches. It checks the step losses and all final model and auxiliary weights byte for byte. The benchmark uses the trained `nv-full.pt` checkpoint and includes system load. Its results apply to these short probes.

```sh
.trainenv/bin/python -m matchbox.profile_train artifacts/matchbox/naturalvoices/features-24-v2
.trainenv/bin/python -m matchbox.profile_train artifacts/matchbox/naturalvoices/features-24-v2 --gate-loss .1
```

### What is retained

The working WAVs live in `artifacts/matchbox/naturalvoices/raw`. The source index[^file-2] includes the six-word target transcripts and recording offsets. The original annotation archive[^file-3] includes the control transcripts too. The split manifests[^file-4] refer to the working audio by relative path. Those manifests are the authoritative inputs for model fitting and evaluation.

A separate local cache at `data-cache/cutline-v1` contains independent file copies and SHA-256 inventories. The folder is excluded from version control. APFS clones initially share disk blocks and diverge on modification. A local clone can recover an accidentally deleted working file. Physical disk failure would affect both copies.

An offline restore into a separate directory verified all 85,963 files in the first three snapshots (18,178,604,788 bytes before shared storage). I checked all 40,292 base training paths, opened the 38,190 character targets and ran one CPU optimization step there. This checks that the training inputs can be used after a restore. A full repeat run may yield different floating-point results. No speech or model weights were uploaded.

| Snapshot | Contents |
| --- | --- |
| `base` | Original 9,524 training inputs, existing evaluation sets, downloaded model files, synthetic speech, annotation archive, audio license table, anonymous group index and original reference weights |
| `podcasts` | All 51,405 selected WAVs, including rejected examples, the pinned selection and seven import manifests |
| `labels` | Local recognition results, word times, secondary alignments, training-only character targets, final split manifests, exclusions and quality checks |
| `archives` | Remaining compressed chunks after the initial disk-limited import. These are optional for this experiment. |
| `release` | Calibrated checkpoints, validation evidence, timing traces, aggregate results, the research player and a separate copy of the training code |

```sh
py=.trainenv/bin/python
"$py" -m scripts.nv_cache status
"$py" -m scripts.nv_cache verify
"$py" -m scripts.nv_cache restore
```

`status` reports manifest sizes, available source ranges and full archive digest checks. `verify` hashes both the cached and active copies of the first three groups. `cached` checks just the independent copies. `restore` verifies the cached bytes and restores missing working files. It refuses to overwrite a changed file. Append one or more group names to limit work, for example `restore podcasts labels` or `verify archives`. No cache command contacts a remote service.

For a clean replay after later edits, the local file `artifacts/matchbox/naturalvoices/training-code.zip` preserves the Python and Swift sources, launcher scripts, original reference player, protocol, tests and the training environment's package versions. The speech stays in the separate cache. These optional commands start in the original project root on the same Mac. They create a new directory and restore only the three groups needed for fitting. APFS can share storage blocks when both locations are on the same volume.

```sh
original=$PWD
mkdir cutline-replay && cd cutline-replay
unzip -q "$original/artifacts/matchbox/naturalvoices/training-code.zip"
ln -s "$original/.trainenv" .trainenv
.trainenv/bin/python -m scripts.nv_cache restore --from-cache "$original/data-cache/cutline-v1"
./scripts/train_podcast.sh full repeat-1
```

**Scope of retention.** The complete NaturalVoices release consists of seven compressed files totaling 83,850,664,805 bytes. All seven passed their source checksums during import. Before the request to keep source files, the initial importer had been discarding processed byte ranges to stay within the Mac's free space. The initial offline snapshot[^file-5] preserves 10,580,859,553 bytes of complete ranges, including archive 1 and the end of archive 2. We later fetched archives 3 and 6 for the separate phone validation. The 29 December inventory verified all three complete archives and counted 36,221,953,670 bytes of usable ranges in total. The cache snapshot and the working directory can share physical blocks. Four earlier interrupted ranges are preserved separately and excluded from that total. The retention inventory[^file-6] distinguishes complete archives, partial ranges and extracted data. Repeating this experiment uses the retained inputs. Adding new clips outside that set may require fetching part of the original release again.

The downloader keeps new completed ranges. If all originals are needed, set `CUTLINE_NV_ARCHIVES` to a folder with sufficient free space before using `python -m scripts.nv_transfer PART`. Each compressed part is checked against its pinned hash. Completed ranges already in that folder are reused. An import of a previously selected part verifies its existing WAV files first, so restoring an existing selection does not pull the original archive again.

### Follow a run

Open [monitor_podcast.command](../scripts/monitor_podcast.command) on the Mac to start or locate the read-only phone dashboard. It prints the address to use over Tailscale and falls back to Mac-only access when there is no tailnet address. The equivalent local-only command is below.

```sh
.trainenv/bin/python -m scripts.nv_dashboard --host 127.0.0.1 --port 8767
```

For the phone, use the Mac's Tailscale IPv4 address as the host instead of loopback. Open the corresponding HTTP URL on the same tailnet while the Mac is awake. The private monitor has no training controls and serves only the page and sanitized aggregate JSON. A standalone snapshot works without a running server.

The dashboard now opens on the [word detection study](DETECTION.md). Expand **Earlier work** for the Matchbox training and audio coverage comparison. Higher full-word coverage means fewer missed or partly audible words at a 500 ms delay. Lower false bleeps per clean hour mean fewer interruptions. Before selection the comparison uses 764 development words. The final test uses 938 different words. The results card switches to the chosen model's test measurement, then to its native Mac measurement. The development table keeps the same 764 words so the six runs stay comparable.

Open **What got through?** for targets left completely untouched, partly replaced or masked by an unrelated trigger. **Would a longer delay help?** varies playback buffering while keeping the predictions fixed. These two sections use the reference model's timings. The local snapshot `artifacts/matchbox/Cutline-progress.html` has the same controls and requires no connection.

The six segments show which runs have trained and been scored. A run can train on the GPU while its predecessor is scored on the CPU. Calibration evaluates 85 sensitivity settings on each of five development sets. The first two partial-data pilots do not count toward the six. Open **Run details** to inspect a particular run. Loss is a training diagnostic within one run. Changing the training recipe can change the loss scale. Use **Compare all six runs** for the outcome comparison.

```sh
.trainenv/bin/python -m scripts.nv_dashboard --snapshot artifacts/matchbox/Cutline-progress.html
node --test matchbox/tests/dashboard.test.js
```

The training process uses the Mac GPU through PyTorch MPS. Its Metal allocator is limited to 3,072 MiB. The displayed Metal peak samples driver allocation, which includes cached buffers. The resident high-water mark is a separate process measurement. Adding them would double-count some unified memory. Neither measure includes the other processes. Only the requested crops of half-precision MFCCs are read into each batch. Without an explicit shared feature directory the scratch file is automatically released on exit. Every audio file remains intact. Set `DEVICE=cpu` for a CPU run.

## Rebuild labels from the pinned sources

Only use this section to reconstruct the data preparation, preferably in a separate workspace. The first step requires the [base environment and speech sets](MATCHBOX.md). New downloads use the [pinned NaturalVoices VC 870 h release](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h/tree/cf8532b9fa1875eada6af5d76bd39c882c8ed90b) from Du and colleagues, the [recording license table](https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv), and a [SPARC](https://huggingface.co/datasets/timtsapras23/SPARC) recording linkage table. The lookup is reduced to anonymous recording components. The original speaker attributes are unnecessary for a rerun.

The speech recognizer and forced aligner run separately with MLX Audio on Apple silicon. Point `MLX_PY` at an installed Python 3.12 environment matching [voice-requirements.txt](../matchbox/voice-requirements.txt). The PyTorch trainer uses Python 3.11 with [requirements.txt](../matchbox/requirements.txt). These tools take different dependency versions.

```sh
py=.trainenv/bin/python
"$py" -m scripts.nv_assets
"$py" -m scripts.nv_select select
"$py" -m scripts.nv_select import 5 6 3 4 0 2 1 --rolling --workers 4
"$py" -m scripts.nv_overlap

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
"$MLX_PY" -m scripts.nv_label 5 6 3 4 0 2 1 --wait-minutes 40
"$py" -m scripts.nv_teacher 5 6 3 4 0 2 1 --wait-minutes 40
"$py" -m scripts.nv_dataset
"$py" -m scripts.nv_teacher --assemble
"$py" -m scripts.nv_quality
"$py" -m scripts.nv_cache pin base podcasts labels
```

Run the labeler and CPU teacher in separate terminals to overlap them with each other and the importer. Each can start after the first part is available and can resume from verified results. The labeler flushes completed groups of equal-length utterances. The CPU teacher checkpoints completed parts. Set the wait time according to the download speed.

The source transcript supplies candidate spellings. [Parakeet TDT](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v2) checks the word sequence. [Qwen3 ForcedAligner](https://huggingface.co/mlx-community/Qwen3-ForcedAligner-0.6B-8bit) estimates boundaries. The MLX Audio 0.4.5 adapter broadcasts the shared positional encoding for exact-length batches. Wav2Vec2 supplies independent CTC boundaries for sensitivity analysis and auxiliary character labels for the training split only. The character head is discarded after training. No large teacher model runs in the iPhone player.

## Train and calibrate

The pilot and first-archive runs proved that model fitting can overlap the ongoing download. They used partial inputs and are ineligible for selection. All main candidates use the same speech splits, 74,118 model parameters and 20 ms serving step.

| Recipe | Starting weights | Epochs | Future MFCC frames | Training change |
| --- | --- | ---: | ---: | --- |
| `control` | NVIDIA | 24 | 24 | Add podcast word supervision, keep the original character labels |
| `warm` | Original Cutline | 12 | 24 | Smaller learning rate, target-focused crops, additional varied podcast positives and new character targets |
| `full` | NVIDIA | 24 | 24 | Same as control plus podcast character targets |
| `context` | NVIDIA | 24 | 30 | Focused crops, more varied positives and longer acoustic context |
| `refine` | Full model | 12 | 24 | Smaller learning rate, focused crops and another varied copy of each positive podcast clip |
| `timing` | Full model | 12 | 24 | Same as refine with an extra loss that rewards an early decision and suppresses the strongest false response on clean speech |

These are transfer runs from real pretrained encoders. The NVIDIA recipes reinitialize the small output layer. The warm start retains the original head. Each checkpoint uses the epoch with the highest development frame F1. The separate policy search scores complete words with realistic playout deadlines. The control can start once the word manifests are complete, even while the character teacher is still running.

The timing experiment adapts ideas from [Jose et al. on controlling keyword latency](https://arxiv.org/abs/2206.07261), [Park et al. on smoothed pooling](https://arxiv.org/abs/2001.09246), and [negative sample mining for keyword spotting (PDF)](https://www.microsoft.com/en-us/research/wp-content/uploads/2020/04/ICASSP2020_Max_pooling_KWS.pdf). These papers concern keyword detection. Full audio replacement has an additional deadline. Our [training term](../matchbox/early_loss.py) looks for the best five-frame run within each labeled word that can begin early enough for the 500 ms queue. It separately penalizes the worst five-frame run in the background of each crop, ignoring 80 ms on either side of target labels. The ordinary frame loss remains active on all valid frames. Training uses a coefficient of 0.10. Inference remains the same 74,118-parameter detector. Compare timing to refine to isolate this change with the same initialization, crop sampler, augmentations and learning rate. Each run uses one seed.

```sh
py=.trainenv/bin/python
m=models/matchbox
"$py" -m matchbox.podcast_select "$m/phonetic.pt"
for kind in control warm full context refine timing
do
    ./scripts/train_podcast.sh "$kind"
    "$py" -m matchbox.podcast_select --workers 1 "$m/nv-$kind.pt"
done
"$py" -m matchbox.podcast_select --freeze "$m/phonetic.pt" "$m/nv-control.pt" "$m/nv-warm.pt" "$m/nv-full.pt" "$m/nv-context.pt" "$m/nv-refine.pt" "$m/nv-timing.pt"
```

These commands use one CPU worker during calibration to keep load modest. The original run used up to three workers while other work was in progress. I reduced that to one for Refined and used two for Timing. The worker count affects wall time. It has no role in threshold selection.

The [protocol](PODCAST_PROTOCOL.md) defines the 85 presets per model, weighted development score and two independent clean-speech constraints. A freeze records the eligible alternatives, selected settings, data fingerprints, protocol, overlap audit and model hashes. Replaying an existing freeze verifies model identity. A new design needs an independent test set once test results have been inspected. The two continuation recipes default to `models/matchbox/nv-full.pt`. Set `FULL_CHECKPOINT` to a different full-run checkpoint to repeat them from those weights.

## Export and verify the iPhone build

The following commands assume a completed freeze in `artifacts/matchbox/naturalvoices/validation/selection.json`. Never replace the original detector or `apple/Assets` when building this variant.

```sh
py=.trainenv/bin/python
b=artifacts/matchbox
nv=$b/naturalvoices
a=$b/Cutline-Podcasts/Assets
ckpt=models/matchbox/podcast-detector.pt
"$py" -m scripts.nv_release
"$py" -m matchbox.package --selection "$nv/validation/selection.json" --output "$ckpt" --assets "$a"
"$py" -m matchbox.podcast_eval --workers 2 --candidate "$ckpt"
"$py" -m matchbox.podcast_diagnostics
"$py" -m matchbox.benchmark --workers 1 --model "$ckpt" --out "$nv/legacy-test"
./scripts/build_bench.sh
"$py" -m scripts.verify_native --assets "$a" --checkpoint "$ckpt" --out "$nv/native"
"$b/censor-render" "$a" "$a/Example.wav" "$nv/native/Filtered.wav" beep 500 > "$nv/native/Filtered.json"
"$py" -m scripts.verify_speech --assets "$a" --sets podcast --include-clean --reference-cases "$nv/evaluation/candidate-cases.json" --out "$nv/native/podcasts.json"
"$py" -m scripts.verify_speech --assets "$a" --include-clean --dashboard --out "$nv/native/previous-sets.json"
"$py" -m scripts.verify_calls --assets "$a" --out "$nv/native/live-calls.json"
"$py" -m scripts.pace_native --assets "$a" --seconds 60 --out "$nv/native/paced.json"
"$MLX_PY" -m scripts.nv_listen --candidate "$a" --dashboard --out "$nv/native/listen.json"
"$MLX_PY" -m scripts.nv_listen --demo --candidate "$a" --out "$nv/native/demo-listen.json"
"$py" -m scripts.nv_release --archive
"$py" -m scripts.nv_dashboard --snapshot "$b/Cutline-progress.html"
"$py" -m scripts.nv_cache pin release
"$py" -m scripts.nv_cache verify base podcasts labels archives release
"$py" -m scripts.nv_cache status > "$nv/retention.json"
```

The [delay diagnostic](../matchbox/podcast_diagnostics.py) reuses the exact events from the frozen policies. It removes the playback deadline while retaining the same detection times, 170 ms roll-in, 160 ms roll-out and event matches. A matched word fully covered only in that replay is recoverable with enough buffering. A remaining boundary gap requires a different mask or prediction. No extra delay can add missing detections. This calculation does not re-score candidates or change the player.

The Mac command-line filters and the project share the same Swift implementation. A 16 kHz Float32 PCM source can pipe into `artifacts/matchbox/censor-stream artifacts/matchbox/Cutline-Podcasts/Assets beep 500`. A serial worker must keep inference outside a real-time render callback. The built-in player analyzes a file before playback and simulates the same deadline. A native phone build still needs real-device profiling before making claims about execution, power or sustained latency.

Keep the checkpoint for local noncommercial research. The [original training sources and restrictions](../apple/README.md) continue to apply. No human podcast recordings, speaker tables, transcripts, or training-only models are included in the player archive.

[^file-1]: Research Mac · `artifacts/matchbox/cache-cleanup-20261229.json`
[^file-2]: Research Mac · `artifacts/matchbox/naturalvoices/selection.json`
[^file-3]: Research Mac · `artifacts/matchbox/public/naturalvoices/annotations.tar.gz`
[^file-4]: Research Mac · `artifacts/matchbox/podcast`
[^file-5]: Research Mac · `artifacts/matchbox/naturalvoices/retention-20261227.json`
[^file-6]: Research Mac · `artifacts/matchbox/naturalvoices/retention.json`
