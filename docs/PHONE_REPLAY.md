# Reproduce the phone comparison

[Results](PHONE_VALIDATION.md) · [Locked comparison](EARLYBIRD_DISTILL_PROTOCOL.md) · [Training setup and prior device work](CADENCE20_REPLAY.md) · [App checks](../podcasts/Tuned.md)

For the current TinyASR release, use the [Build 12 checks](../podcasts/README.md#build-12-with-tinyasr) and [playback comparison](PODCAST_PLAYBACK.md). The instructions below reproduce the earlier short-preview study.

Run from the project directory on this Mac using zsh. All paths here are local. The report and grading tools need no network access. The display can be refreshed without a training account, a phone or the GPU. Leave the original files and receipts in place.

## Rebuild the dashboard from saved decisions

The replay input files, checksums and reports live under `artifacts/detection/student`. The repository contains separate Python environments for speech alignment and MLX.

```sh
export PYTHONPATH=.:.phonemeenv
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=artifacts/detection/student
cpu=.trainenv/bin/python
mlx=../lfm-audio-inference-lab/.venv/bin/python

$cpu -B -m detection.student.report --complete --student
$cpu -B -m scripts.export_phone_report
$cpu -B -m scripts.export_choices --publish
$cpu -B -m scripts.export_experiments
$cpu -B -m scripts.nv_dashboard --snapshot artifacts/detection/cadence20/dashboard.html
$cpu -B -m scripts.export_phone_report --check
$cpu -B -m scripts.export_choices --check
$cpu -B -m scripts.export_experiments --check
node --test matchbox/tests/dashboard.test.js
$cpu -B -m pytest -q tests/test_student*.py tests/test_experiment_ideas.py tests/test_phone_tradeoffs.py \
  detection/tests/test_cadence{,_paired,_release}.py
```

The phone report exporter also rebuilds [the listening chart](phone-tradeoffs.svg) and its text equivalent. Its check compares both to the saved evidence. The [Tradeoffs tab](LOCAL_DEMOS.md#dashboard) uses the same app timing. Changing samples leaves all player settings and model cutoffs untouched.

Two checks account for the difference between aggregate rates and a particular listening session.

- [Switching models](../scripts/listening_burden.py) pairs the same recordings, original start times and word boundaries. It counts merged gaps that miss all reference words. A gap plays through in the other version only when none of the other version’s mutes overlap even part of it. Touching endpoints share no samples.
- [Speaker mix](../scripts/listening_groups.py) uses the same 938 decisions with one observation per marked word. It counts speaker groups where each model leads or ties, then compares weighting all words equally with averaging the group percentages equally. It checks the group totals and both averages against the paired report. The three largest groups are defined by number of targets alone.

For the single-page PDF use a Python environment with ReportLab 4.4.10. The bundled runtime on this Mac includes it.

```sh
print_python=~/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python
$print_python -B -m scripts.export_phone_brief
$print_python -B -m scripts.export_phone_brief --check
```

`--complete --student` checks that both phone detectors, the previous compact detector and all three E02 choices have the required measurements. Run this check after the last replay. The exporter encodes only numeric aggregates. The local status service reads the dashboard from disk, so uploading or restarting it is unnecessary.

## Regrade the existing models

Regrading reuses saved alerts. The `old` results use the previous 938-word benchmark. The other checks use detector traces generated from audio with no labels in the input. The fresh references never select thresholds or checkpoints.

```sh
$cpu -B -m detection.student.fresh_score held other ordinary confusable long \
  --methods staged acoustic rapid direct
$cpu -B -m detection.student.editor_check
$cpu -B -m detection.student.historical
$cpu -B -m detection.student.independent score
$cpu -B -m detection.student.context score
$mlx -B -m detection.student.interruptions direct staged rapid
$mlx -B -m detection.student.audibility held other
$mlx -B -m detection.student.boundaries held other
```

The separate word timing check uses the CORAAL labels. The context check compares the same excerpts with and without state resets. The interrupt check uses four-second windows around extra alerts. The last two commands run a second transcription on the edited podcasts and reference masks. They share a local cache keyed by waveform. Run them in sequence. These commands regrade the references only. To include E02 in the listening and transcript checks as well, run the commands at the end of [E02 stages](#e02-stages), starting with `detection.student.interruptions direct staged rapid student`, before rebuilding the dashboard.

The report also checks the [effect of preceding speech](../detection/student/history.py) by cropping the isolated and joined alert traces to the same whole input packets. It confirms the audio samples on both paths match and clips the evidence used to extend a cut. This uses the same alerts and requires no further detector inference.

## Listen without model names

Build after the independent and soundalike replays. The page is self-contained, including the original mono audio, the exact cut ranges and the model names for the reveal. It checks each clip against the saved grade and PCM hashes. Use the local file `artifacts/detection/student/phone-listening.html` directly or serve it privately. A URL ending in `#100`, `#250` or `#500` selects the initial delay. Returning to the page after a reload clears votes and reshuffles letters.

```sh
$cpu -B -m detection.student.listen build --student
$cpu -B -m detection.student.listen serve --port 8773
```

With `--student`, the 500 ms playlist includes four edits per clip. The two shorter previews include three. The earlier compact detector only qualified for the 500 ms comparison. The server loads the page into memory once, so restart this process after rebuilding the page.

For a later session, open [phone-listening.command](../scripts/phone-listening.command) on the Mac to serve the saved playlist again. It checks whether the exact page is already running first. Open [monitor_podcast.command](../scripts/monitor_podcast.command) separately to restart the dashboard. These launchers run on demand. Neither installs a startup service.

The server binds to the Mac’s Tailscale address. At launch it requires a single online iOS peer under the same account and serves only those two devices. It offers one read-only page with no uploads. Stop it with Control-C. For desktop-only checks use `serve --local --port 8873` instead. The five clean clips are selected examples of interruptions. Never use these clips to estimate the false-alarm rate or to pick thresholds.

## Earlybird cutoff check

This [supplementary comparison](COMPACT_CUTOFF_PROTOCOL.md) changes only the alert threshold on already saved Earlybird scores. On this Mac the settings are locked. The first command verifies the lock and the second replays all three original configurations and both stricter rules on the earlier test set. The optional final command recalculates the control-only cutoffs from development data and requires an exact match. No command trains weights or changes the published detector.

```sh
$cpu -B -m detection.student.cutoff verify
$cpu -B -m detection.student.cutoff_score
$cpu -B -m detection.student.cutoff dev
```

The control-only settings and scores in `artifacts/detection/student/cutoff/control-only.json` and `artifacts/detection/student/cutoff/old.json` live separately from the E02 run. The report includes the results only after checking both files against the program, protocol, original scores and per-clip records.

## Replay on the Mac

Use the pinned binaries and original model files from the device build. The two detector exports in `artifacts/podcasts/paired` and the `parity.json` record protect the input version. The reference replay resumes after each clip, including entire conversations. A pause factor of 0.68 schedules about 680 ms of rest per second of inference. The posted completion percentage counts 80 ms packets, including the final flush and the four phases for the podcast targets. Each model evaluates all three delays during its pass.

```sh
$cpu -B -m detection.student.playlists held other ordinary confusable long --qa
nice -n 18 $cpu -B -u -m detection.student.native \
  held confusable other mfa ordinary long context --pause 0.68
nice -n 15 $mlx -B -u -m detection.student.compact direct \
  held other confusable ordinary long --rest 0.09
nice -n 15 $mlx -B -m detection.student.independent direct
nice -n 15 $mlx -B -m detection.student.context direct
nice -n 15 $mlx -B -m detection.student.serial direct
```

For a source audit the two Swift programs compile with the same application code. Write a new build to a separate path. A new compiler or a changed detector should get a separate result directory and fresh parity checks. The saved masks came from `StudentEditCheck` using the two actual episode editors.

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun swiftc -swift-version 5 -O -j 1 -whole-module-optimization -D NEMO_CHECK \
  -module-cache-path artifacts/podcasts/swiftcache \
  podcasts/App/{Models,LiveSpeech,PairedPCM}.swift podcasts/App/Nemo*.swift \
  podcasts/Tests/StudentReference.swift -o "$root/StudentReference-review"
xcrun swiftc -swift-version 5 -O -j 1 -whole-module-optimization -D STREAM_CHECK \
  -module-cache-path artifacts/podcasts/swiftcache apple/Shared/Detector.swift \
  podcasts/App/{Models,SpeechScan,EpisodeStream,EpisodeFilter,WordCheck,RangedAudio,LiveSpeech,Nemo*,FullEpisodeCheck,PairedPCM}.swift \
  podcasts/Tests/StudentEditCheck.swift -o "$root/StudentEditCheck-review"
```

## Check data provenance

`fresh/podcasts/plan.json` records the sampling decision. The original NaturalVoices archives 1, 3 and 6 are retained. `fresh/checks/plan.json` records the optional 41-word CORAAL check. `fresh/open-yap` retains the public conversation files and provenance. `fresh/context/playlist-lock.json` records all 3,493 published excerpts used for the two joined lists. The local corpus does not supply the deleted portions of the source episodes. Never add the isolated, shifted and joined counts as independent examples.

```sh
$cpu -B -m detection.student.podcasts
$cpu -B -m detection.student.podcasts 1 3 6
$mlx -B -m detection.student.label 1 3 6 0
$cpu -B -m detection.student.independent prep
$cpu -B -m detection.student.context prep
```

The [sources and usage notes](PHONE_VALIDATION.md#where-the-new-speech-comes-from) apply to all retained audio, with separate terms for the different collections.

### Which timing files to use

Compare E02 speed only from `fresh/serial-<checkpoint>-<preview>.json`. Those files time each 320-sample update through the decision on one stream. The batched files in `fresh/native/student` accumulate the three sets of decisions for a recording. The single `activeSeconds` field and the batch speed derived from it belong to the last pass on that recording. They cannot distinguish the three checkpoints. Alert and extension arrays are keyed by preview, with separate weight fingerprints. The published E02 speed numbers use only the independent serial files.

### Check differences between batch and single-stream playback

The separate [streaming check](../scripts/student_stream_check.py) reruns only sets where the saved timing run found a changed alert or edit. For each disagreement it evaluates both gate implementations on the exact same scores, compares times and score margins, and reconciles the totals with the original timing run. It writes a local diagnostic (`artifacts/detection/student/results/stream-audit.json`). This check never overwrites the original timings, decisions or thresholds.

```sh
nice -n 15 $mlx -B -u -m scripts.student_stream_check
$cpu -B -m scripts.student_stream_check --check
```

## E02 stages

Primary results and the dashboard remain available offline. To replay all ten historical classifiers after cleanup, restore the 14 secondary score arrays first. Use a signed-in environment with `huggingface_hub` and access to the [private archive](../backups/README.md).

```sh
HF_HUB_OFFLINE=0 python3 scripts/restore_cutline.py predictions --prefix artifacts/detection/student --restore
```

Run the following only to revalidate the training cache. These steps do inference and verify arrays. The payload is reproducible from the training split alone.

If the original front-end receipts remain after [cache cleanup](../backups/README.md), run `$mlx -B scripts/restore_cutline.py front --restore` first. It rebuilds missing arrays in scratch space and checks them against the archived hashes. A fresh run without those receipts can start directly with the commands below.

```sh
$cpu -B -m detection.student.original
$mlx -B -m detection.student.front
$mlx -B -m detection.student.rapid
$cpu -B -m detection.student.pack
```

The private worker entry point is [student_modal.py](../scripts/student_modal.py). `bundle` packages the allowlisted Python sources locally. Its separate `upload` and `train` stages use a private Modal profile and a temporary volume. The planned scope is one worker with a $5 compute target. Keep credentials outside the repository. A success receipt and local verification of every returned weight precede `cleanup`. The local caches and results are retained. The private dashboard contains aggregate measurements only.

After a successful, verified fit, choose on development data and lock the chosen settings **before** test inference. The 20 ms compact detector uses one new block of 320 samples per tick. The serial test times exactly that path, including the decision gate.

First compare all ten returned classifiers on a 96-tick fixture from the training split. The first command builds the PyTorch reference. The second checks the MLX batch and one-tick paths and saves the maximum errors in `head-checks/checks.json`.

```sh
$cpu -B -m scripts.check_student_heads torch
$mlx -B -m scripts.check_student_heads mlx
```

For live progress, the [offline runner](../scripts/run_student_checks.py) executes the same sequence in low-priority processes. It checks the prepared inputs, records local logs under `artifacts/detection/student/logs`, and publishes only counters. Choose a first and last stage when resuming. The recommended groups are below.

```sh
nice -n 15 $cpu -B -u -m scripts.run_student_checks infer-dev select
$cpu -B -m scripts.export_student_bundle
$cpu -B -m scripts.export_student_bundle --check
$mlx -B -m scripts.check_student_bundle
$cpu -B -m scripts.compact_profiles
$cpu -B -m scripts.compact_profiles --check
nice -n 15 $cpu -B -u -m scripts.run_student_checks infer-test app
nice -n 15 $cpu -B -m scripts.student_contrasts
nice -n 15 $cpu -B -m scripts.student_misses
nice -n 15 $cpu -B -m scripts.student_groups
nice -n 15 $cpu -B -u -m scripts.run_student_checks replay report
$cpu -B -m scripts.student_contrasts --check
$cpu -B -m scripts.student_misses --check
$cpu -B -m scripts.student_groups --check
```

The paired comparison reads all 30 saved test decisions and checks the selection and per-file hashes. It compares each of four teacher variants to labels alone, then isolates the additional feature targets by comparing the last two variants. Speaker groups stay together during resampling. The primary comparisons and the stricter development settings stay separate.

The diagnostic in [student_misses.py](../scripts/student_misses.py) replays the gate for every target clip against the selected alerts. It partitions unmatched words by the original matching window, verifies the reference audio, gate and weights for each 500 ms teacher route, and produces anonymous counts (`artifacts/detection/student/results/miss-audit.json`). It never changes a rule or uses a later score to decide an earlier alert.

The [class review](../scripts/student_groups.py) groups the 500 ms outcomes by the six marked spellings and counts alerts by the five detector classes. It uses the three largest groups by number of marked examples for each word. It also pairs the old and new compact detectors on the research clock. The review is descriptive and has no role in model selection.

The compact export materializes each distinct development pick under `models/detection/earlybird-e02`. The byte count is for its complete speech weights and classifier. Shared input layers are included in each standalone model. Teacher projections, optimizer state, speech and calibration clips stay out. The small configuration file maps each preview to its selected model and rules. The bundle check verifies scores and alert times on the first eight development clips in each of the three categories. A separate iPhone implementation is needed to measure its sustained device speed.

The local archive `models/detection/earlybird-e02/profiles.zip` stores shared arrays once. Read a single setting with `config, rule, speech, head = load_profile(path, 500)` from [compact_profiles.py](../scripts/compact_profiles.py). The verifier compares reconstructed weight files byte for byte against the standalone exports and checks the rules and class map. The archive is for local research. Using it in the iPhone player still requires a runtime for Earlybird.

For individual commands, the equivalent evaluation steps are below. The initial development and selection commands must succeed before any test replay.

```sh
$mlx -B -m detection.student.predict dev
$cpu -B -m detection.student.evaluate dev
$mlx -B -m detection.student.predict test
$cpu -B -m detection.student.evaluate test
$cpu -B -m scripts.student_contrasts
$cpu -B -m scripts.student_misses
$cpu -B -m scripts.student_groups
$cpu -B -m detection.student.historical --engines student
$mlx -B -m detection.student.compact student held other confusable ordinary long
$cpu -B -m detection.student.fresh_score held other confusable ordinary long --methods student
$mlx -B -m detection.student.independent student
$cpu -B -m detection.student.independent score --methods student
$mlx -B -m detection.student.context student
$cpu -B -m detection.student.context score --methods student
$mlx -B -m detection.student.serial student
$mlx -B -m detection.student.interruptions direct staged rapid student
$mlx -B -m detection.student.audibility held other --methods staged rapid direct student
$mlx -B -m detection.student.boundaries held other
$cpu -B -m detection.student.listen build --student
$cpu -B -m detection.student.report --complete --student
```
