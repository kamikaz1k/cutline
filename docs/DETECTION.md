# Cutline · local word detection

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

[Measurements and limits](DETECTION_RESULTS.md) · [Latency and predictive context](LATENCY.md) · [Frozen protocol](DETECTION_PROTOCOL.md) · [Dashboard setup](#follow-the-measurements) · [Prior small model](PODCAST_RESULTS.md)

## Try a recording

These commands use the [local research setup](#environments-and-local-copies). Run them from the project root. The original synthetic example contains explicit words and stays on the research Mac. Substitute a WAV you have permission to use. Nothing is played aloud. The file is decoded locally. A line of JSON arrives for every target alert. There is no continuous transcript.

```sh
./scripts/detect.sh balanced apple/Assets/Example.wav
./scripts/detect.sh stagedtext apple/Assets/Example.wav --bits 4
./scripts/detect.sh compact apple/Assets/Example.wav
./scripts/detect.sh student apple/Assets/Example.wav
```

With FFmpeg on the path, the launcher reads a local audio file such as a podcast MP3, M4A or WAV and converts its first audio track to 16 kHz mono. Without it, supply a 16 kHz mono 16-bit PCM WAV. For a pipe use a dash as the file name. The expected format is 16,000 samples per second, one channel, signed 16-bit little-endian, without a WAV header.

```sh
ffmpeg -loglevel error -i apple/Assets/Example.wav -ac 1 -ar 16000 -f s16le pipe:1 | ./scripts/detect.sh balanced -
```

Each alert contains a class in `label`, the consumed audio time in `input_ms`, and that step's elapsed compute time in `step_ms`. The two related F-word spellings share a class. The input clock is the time when evidence became available. Actual delivery also depends on computation, queueing and input transport. It does not tell you the word's exact start or duration. No silence, beep or background editing is applied by this command.

For the direct classifier the first step consumes 320 samples and each subsequent step consumes 1,280. At end of file, the default replay adds silence to allow a word that ended at the boundary to be detected. It never backdates those alerts. Use `--no-flush` to stop at the last complete input block. The system processes files as quickly as possible. A live pipe naturally waits for more input.

| Mode | What runs |
| --- | --- |
| `head` | Frozen 80 ms streaming speech encoder with a sensitive direct classifier |
| `balanced` | The same classifier with a two-per-hour development threshold |
| `strict` | A one-per-hour development threshold |
| `assisted` | Balanced plus later spelling alerts from the same encoder's streaming decoder |
| `combo` | A higher-sensitivity joint configuration with a six-per-hour development budget |
| `blend`, `blendtext` | Exploratory weighted two-frame detector, alone or with spelling alerts |
| `staged`, `stagedtext` | Early acoustic signals plus a second check 240 ms later, with optional spelling recovery |
| `compact` | First 16 layers only, with 4-bit dense weights and the selected distilled head. No decoder |
| `student`, `labels` | Two 1.37M-parameter CPU networks trained with or without distillation |
| `studentstrict`, `labelsstrict` | The same respective CPU models with lower sensitivity |

All budgets are calibration targets. Actual false-alert rates change with the audio. `--reference` uses the original streaming attention implementation for a large model. By default the optimized path precomputes relative position projections and caches prior keys and values. The grouping and floating-point rounding differ slightly across implementations.

## Check a 500 ms edit

The research Mac keeps the input in `apple/Assets/Example.wav`. The two renders in `artifacts/detection/` are `Example-500-staged.wav` and `Example-500-stagedtext.wav`. All versions may contain explicit words. With the original files, run `.trainenv/bin/python -m detection.verify_demo` to check counts, timings and unchanged audio. The local report is `artifacts/detection/demo-500-verified.json`.

For the new detector, the bounded rendering example reads 20 ms PCM blocks and simulates a 500 ms delayed player. The saved WAV omits the initial wait so its samples line up with the source. The editor charges measured step times, any queue buildup, callback rounding and a 20 ms scheduling margin. No reference timings enter the render. This example runs as fast as the file can be processed. It does not play or capture sound.

```sh
export M="${CUTLINE_MLX_PYTHON:-../lfm-audio-inference-lab/.venv/bin/python}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$M" -m detection.render500 apple/Assets/Example.wav my-example.wav --mode staged --bits 4
```

Use a fresh WAV name. The JSON file beside it contains class numbers, signal times, service times, current backlog and the half-open sample spans edited. Select `--silence` for mute or use the default short tone. The WAV must be signed 16-bit mono 16 kHz. The chosen development window is local at `artifacts/detection/mask500-dev.json`. This is a simulation with automatic labels. Some target speech may remain audible.

## Follow the measurements

[Open the private training monitor](LOCAL_DEMOS.md#dashboard) over Tailscale while this Mac is awake. The top section compares 4-bit and original weights on the same podcast clips. It includes measured processing and queued work. **How did other recordings compare?** holds one setting fixed across sources. **What made alerts late?** breaks down missing words, late evidence and time spent computing. The clip comparison below it has its own deadline control. Its optional 40 ms allowance is a sensitivity check. Open **How did live replay compare?** to switch recordings and compare different settings. Earlier runs and their training batches, checkpoints and loss histories are separate from the held-out results.

The top percentage applies to the current set. **Both sizes combined** counts completed 80 ms updates across the two precisions and five sets, weighted by the number of updates. Open **Replay breakdown** to see which recordings are finished or pending for each model. Some calls take several minutes between counts. The elapsed time and estimate move every few seconds while a call is running. A count advances only when the replay confirms completed work. **Audio check** tracks a separate pass in batches of 24 clips. It compares an independent recognizer before and after applying the 4-bit edits.

Select **4-bit** or **FP16** above the podcast results to change the detailed counts, the breakdown of delays and the comparison with other recordings. The side-by-side table keeps both rows visible. The monitor serves aggregate numbers only. If the Mac restarts, [launch the monitor](../scripts/monitor_podcast.command) again or use the local snapshot at `artifacts/matchbox/Cutline-progress.html`. No cloud service is needed.

**What if the first sound can pass?** compares the strict edit with one that allows only the opening phone. The speech after it, including the ending, must all be covered. The 99, 100 and 250 ms rows simulate shorter playback queues with the same decisions. With 4-bit Staged + text selected, the 250 ms audio check below the table uses only newly passing single-target, single-beep clips. See the [phoneme scoring method and uncertainty](DETECTION_FIRST_SOUND.md).

## Environments and local copies

The existing `.trainenv` uses Python 3.11, PyTorch MPS and [the training requirements](../matchbox/requirements.txt). The MLX path uses the separate existing Python 3.12 environment at `../lfm-audio-inference-lab/.venv` on this Mac. The code only reads that environment. Set `CUTLINE_MLX_PYTHON` or `CUTLINE_CPU_PYTHON` to select another interpreter for the launcher. For a separate MLX installation use the [version pins](../detection/mlx-requirements.txt) with Python 3.12 on Apple silicon. The local package `artifacts/detection/Cutline-small.zip` needs only NumPy, SciPy and Python 3.11 for inference.

The [cache guide](PODCAST.md) covers the source recordings and labels. The extra `streaming` snapshot pins the [model revision](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b/tree/e550040c0478027ed679b2b6b0d055502c103663). The `features` group contains the exact model inputs, 80 ms representations, activation scales, reference decoder events, student spectrograms and training-only distillation targets. The `detection` group preserves detector checkpoints, deployment weights, scores and replay evidence. These local snapshots share disk blocks on APFS. A cache restore will refuse to overwrite a modified file.

```sh
.trainenv/bin/python -m scripts.nv_cache verify streaming features detection
.trainenv/bin/python -m scripts.nv_cache status
```

These files include research data and derived model artifacts. Keep them local. The full original seven-archive release includes tens of gigabytes of unused recordings that were never retained during the initial streaming import. Every input selected for these runs is available without downloading it again.

## Repeat the study

The [frozen rules](DETECTION_PROTOCOL.md) distinguish the original test, secondary checks, and follow-ups after test results were visible. To inspect a result, use the saved scores or the CLI above. Use a separate empty experiment directory to rerun training. The reference weights, locks and cached inputs are deliberately protected. The code archive, including the tests and example, is stored locally at `artifacts/matchbox/naturalvoices/training-code.zip`.

### Replay the existing models without retraining

Save the absolute paths to the original cache, Python environments and zip before switching directories. Keep the cache on the same APFS volume to share file blocks. In the new directory run the following with the environment variables set to the original paths. Use the same Python versions as in the project. The shell variables `P` and `M` are executable paths, not directories.

```sh
unzip -q "$CODE_ZIP"
"$P" -m scripts.nv_cache restore base podcasts labels release streaming features detection --from-cache "$CACHE"
export CUTLINE_MLX_PYTHON="$M" CUTLINE_CPU_PYTHON="$P"
./scripts/detect.sh blendtext apple/Assets/Example.wav
./scripts/detect.sh student apple/Assets/Example.wav
```

Use a new name such as `--name check-another-mac` on `detection.replay` to measure the hardware again. With no new name, replay verifies the previous shards and resumes incomplete work. Reusing previous timing files cannot produce an independent timing measurement. Only compare alert times to the same clock. The automatic boundary grid, model compute, and any audio playback queue each contribute different errors.

### Train again from retained speech

For a separate run, start from the code zip in another empty directory. Restore only `base podcasts labels release streaming`. This includes the original Matchbox weights and test evidence needed for the paired baseline. The two speech models use independent local Python environments. Set `P` to the PyTorch Python executable and `M` to the MLX one. The commands below expect the local files in those cache groups. A missing streaming model can also be fetched by running `"$P" -m detection.assets`, which verifies the pinned sizes and hashes.

```sh
set -e
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
"$P" -m scripts.nv_cache restore base podcasts labels release streaming --from-cache "$CACHE"
"$P" -m detection.corpus
"$P" -m detection.baseline

"$M" -m detection.nemotron
"$M" -m detection.sweep dev --ms 80 320
"$M" -m detection.live
"$M" -m detection.sweep train --ms 80
"$P" -m detection.fit
"$P" -m detection.evaluate dev
"$P" -m detection.curve dev
"$M" -m detection.bench --clips 64 --seconds 100
"$M" -m detection.compare_streams

"$M" -m detection.sweep test --ms 80 320
for split in dev test; do
  "$P" -m detection.score "$split" matchbox offline nemo80 nemo80fast nemo320 nemo320fast
done
"$P" -m detection.evaluate test
"$P" -m detection.curve test
"$P" -m detection.presets
"$P" -m detection.smooth
"$P" -m detection.calibrate_staged dev
"$P" -m detection.calibrate_staged test
```

The `fast` suffix denotes the verified earlier input schedule. The unsuffixed decoder results keep a conservative extra 80 ms. This distinction concerns audio availability. The optimized key/value cache is a separate change to computation. The classifier uses the earlier schedule throughout.

The second stage holds the acoustic student architecture, training and selection procedure fixed. It runs once with a teacher and once without. All training supervision uses the training partition. Fitting a new teacher also requires recomputing its distillation targets.

```sh
"$P" -m detection.small_data train dev test
"$P" -m detection.distill
"$P" -m detection.fit_small --teacher
"$P" -m detection.fit_small
"$P" -m detection.evaluate_small
"$P" -m detection.package_small
```

Run the separate weight compression checks once. They fix the direct classifier and thresholds, testing weight precision alone. Use `--bits 8` or `--bits 4` after the audio path in `scripts/detect.sh` to use one of these local files. They include the remaining FP16 speech weights. They do not require loading the large FP16 weight file at runtime. The tokenizer, configuration and trained head are still needed.

```sh
for bits in 4 8; do
  "$M" -m detection.compress "$bits"
  "$M" -m detection.check_compression "$bits"
done
"$M" -m detection.check_compression test
"$P" -m detection.staged_compression
```

The two 16-layer heads share the cached features used above. The teacher-assisted run requires the training-only soft targets from `detection.distill`. After the selection, save just the first 16 layers of the quantized encoder and load that file independently.

```sh
"$P" -m detection.fit --branch labels
"$P" -m detection.fit --branch teacher
"$P" -m detection.branch_score dev
"$P" -m detection.branch_score test
"$M" -m detection.compact
"$M" -m detection.compact_eval dev test speed
"$M" -m detection.compact_replay check
"$P" -m detection.confidence
"$P" -m detection.context_profile
"$P" -m detection.phrase_audit
"$M" -m detection.prior_text
"$P" -m detection.budgets
"$P" -m detection.mask500 freeze
```

The 500 ms study uses its original frozen heads. The independent short-delay training runs (`prefix-head`, `onset-head`) were parked after development, before a test evaluation or deployment selection. The optional research code in `detection/rapid*.py` has no role in these 500 ms results.

Finally feed raw waveform blocks to each detector. The large run shares its encoder across settings. The smaller models run separately on CPU. These exercises can take hours. Run one GPU workload at a time.

```sh
"$P" -m detection.replay check podcasts interviews calls libri cv-adapt --variant student
"$P" -m detection.replay check podcasts interviews calls libri cv-adapt --variant labels
"$M" -m detection.replay check --variant teacher
"$M" -m detection.staged_replay check --variant int4
for variant in int4 teacher; do
  for sample in podcasts calls interviews cv-adapt libri; do
    "$M" -m detection.staged_replay "$sample" --variant "$variant"
    "$P" -m detection.publish
  done
done
"$M" -m detection.offline_field
"$M" -m detection.audit_replay student labels teacher int4
"$P" -m detection.budgets --variants student labels teacher int4
"$P" -m detection.mask500 student labels teacher int4
"$P" -m detection.deadline_audit int4 teacher student labels
"$P" -m detection.transfer_audit int4 teacher
# Optional, before check_playback, to split recognition by first-sound exposure.
# See below for the local PocketSphinx package.
PYTHONPATH="$PWD/.phonemeenv" "$P" -m detection.phone_alignment
"$P" -m detection.first_sound
"$P" -m detection.check_playback --samples-only --opening-probe
"$M" -m detection.check_playback --opening-probe --device gpu
"$P" -m detection.read_ahead int4 teacher --sets podcasts calls interviews cv-adapt libri
"$P" -m detection.read_ahead student labels --sets podcasts calls
"$P" -m detection.publish --done
"$P" -m scripts.nv_dashboard --snapshot artifacts/matchbox/Cutline-progress.html
```

### Reproduce the opening-sound check

The two optional phoneme commands use the timed podcast test subset and existing replay logs. They do not update training labels or decisions. To rescore the retained timings, run just `"$P" -m detection.first_sound`. To produce them again, the local `detection` cache includes the [PocketSphinx 5.1.1](https://pypi.org/project/pocketsphinx/5.1.1/) wheel for Python 3.11 on macOS. Install that wheel in a separate directory before running `detection.phone_alignment`.

```sh
wheel=models/detection/offline/pocketsphinx-5.1.1-cp311-cp311-macosx_10_9_universal2.whl
echo "8cd1ae6f236c2d1941643d87b9136317f628878892fbcb873ab2795f715144d3  $wheel" | shasum -a 256 --check
uv pip install --python "$P" --no-index --no-deps --target .phonemeenv "$wheel"
```

The alignment pass checks the PCM hash, word order and dictionary pronunciation. The saved `phone-anchors.json` contains numeric offsets in reference order. Keep that order when reproducing the alignment. Reordering clips with shared decoder instances changed some automatic boundaries. The code refuses to overwrite different saved times. The [follow-up results](DETECTION_FIRST_SOUND.md) aggregate the accuracy calculation and sensitivity checks. Omit `--opening-probe` on both commands if skipping the first-sound study. That option selects the single-word, single-alert edits that qualify for additional credit at 99 and 250 ms for a separate before/after check. Neither the detector nor the playback decisions depend on these annotations.

### Trace an answer

The three context diagnostics use only local inputs. `context-profile.json` counts prior audio and the sensitivity of deadline scores to the annotated onset. `phrase-audit.json` counts competing continuations in development transcripts. `prior-text-dev.json` checks how much of each preceding phrase was already visible by the annotated onset, replaying the speech decoder on CPU over the cached development states. These files contain aggregate counts. None affects training or threshold selection.

- `artifacts/detection/sample.json` lists splits, disputed clips restored and speaker group counts. Keep the underlying manifests and individual events local.
- `score-<mode>-<split>.json` includes aggregate recall, clean and similar-sounding counts, timing, word and group results. The `-reserve` version adds 40 ms. `paired*.json` and `breakdown.json` summarize uncertainty and error types.
- In the `early-head`, `small-distilled` and `small-labels` subdirectories, `history.json` is the full training record. `selection.json` identifies the retained checkpoint. `locked.json` preserves the settings. `curve-*.json` shows different false-alarm budgets.
- `replay/<model>/<set>/summary.json` contains one-stream timing and word matches. `observed` includes measured compute delay. `input` uses only the amount of audio consumed. `comparison` checks incremental results against faster batched scoring where that reference exists.
- `replay/<model>/<set>/audit.json` independently reconstructs queueing delay, checks every alert and counts extra alerts on timed positives. It includes words detected only during the end-of-clip flush. The default replay comparison for both precisions uses the original FP16 results. The compressed replay audit additionally checks the corresponding compressed batch when available.
- Use the MLX environment for the audit even though this step needs no GPU. It pins the replay version of NumPy (2.5.1). NumPy 2.2.6 rounds the 99th percentile of the FP16 read-speech steps to 16.2392 ms instead of 16.2391 ms and the exact comparison stops. Both versions used the same recorded 32-bit step times. No alert or match changed.
- For podcasts, `deadline-audit.json` separates later input, the exact deadline, computation, no match and the edges of a partial edit. It checks these counts against both the stored queue and the masking report.
- `transfer-int4.json` and `transfer-teacher.json` pair offline localizations with timely streaming signals on exactly the same reference words. To check word mix, the script also multiplies each word's podcast rate by the number of times that spelling occurs in a second sample and sums across spellings.
- `check_playback` feeds the 4-bit Blend and Staged + text decisions and recorded delays back through the 20 ms audio queue for every timed positive podcast clip. With `--samples-only` it checks the output samples without invoking a recognizer. Otherwise it also compares how many target classes Parakeet recognizes before and after the tone. Use `--device gpu` to reproduce the MLX check, or omit that flag for the slower CPU path. It keeps aggregate counts only.
- `compression-choice.json` records the development-only choice. `compressed-<bits>-<split>/summary.json` gives its measured accuracy. `speed.json` in the development folder records single-stream timing.
- `budgets-{dev,test}.json` and `replay/<model>/<set>/budgets.json` show how much target audio remained available at each delay given ideal knowledge of the boundaries. `mask500.json` uses a real edit window. Both score correct triggers one-to-one. `read-ahead.json` simulates a player with already decoded audio, one second of maximum lead and a 500 ms analysis requirement.

For the test suite run `"$P" -m pytest -q detection/tests matchbox/tests` and `node --test matchbox/tests/dashboard.test.js`. The CPU tests use generated arrays and local fixtures. Streaming, device timings and large-model equivalence are checked independently with the replay commands.
