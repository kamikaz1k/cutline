# Cutline · real-time word detection

Cutline tests how much audio a speech detector needs before it can mute a word during podcast playback. The experiments compare timely edits with unnecessary interruptions at 100, 250 and 500 ms of added delay. The vocabulary is limited and the examples include explicit language.

**Try the comparison** · [Hugging Face Space](https://huggingface.co/spaces/kamikaz1k/cutline) · [Read the study](docs/CUTLINE_STORY.md) · [Scoring method](output/cutline-huggingface/space/METHODS.md)

To explore the first timing study offline, open [index.html](output/cutline-huggingface/space/index.html) from a checkout. Run `python3 output/cutline-huggingface/space/metric.py` for a worked example. Both use aggregate results and need no recordings or model downloads.

The private [research model archive](https://huggingface.co/kamikaz1k/cutline) and [historical predictions](https://huggingface.co/datasets/kamikaz1k/cutline-predictions) require separate access. The [local demo guide](docs/LOCAL_DEMOS.md) covers private playback and research dashboards. Paths under `artifacts/` and `models/` generally refer to files generated on the research machine. Recordings, signing credentials and private listening pages are excluded from Git.

[Restore private research files](backups/README.md) · [Check for private data before sharing](backups/README.md#before-sharing)

## Cutline Pods for iPhone

**[Build and install](podcasts/README.md#build-and-install)** · [Public iPhone models](https://huggingface.co/kamikaz1k/cutline-pods) · [Detector guide](podcasts/Tuned.md)

Cutline Pods filters full RSS episodes on the phone. Fresh installations use **Nemotron · 500 ms · Bleep**. Open **Settings → Advanced** to change detectors or lookahead. **Tuned 20 ms** starts at 250 ms. Apple Speech can take over in the background on supported devices. YouTube and Spotify use their own unfiltered players.

On a Mac with Xcode 26 and Python 3.9 or later, run these commands from the repository root.

```sh
podcasts/Scripts/prepare-models.sh --restore
podcasts/Scripts/prepare-sdk.sh
open podcasts/CutlinePods.xcodeproj
```

The model helper downloads about 1.58 GB without a Hugging Face login. It checks both exports before installation. The iPhone app bundles them. Follow [the signing steps](podcasts/README.md#run-on-an-iphone) to use your own Apple development team. The [51-second podcast sample](podcasts/README.md#try-the-podcast-sample) remains in Advanced in builds with the optional recording. No research archive is needed to play episodes.

## Results

**[Phone choices](docs/PHONE_VALIDATION.md)** · [Listening tradeoffs](docs/LOCAL_DEMOS.md#dashboard) · [One-page PDF](output/pdf/cutline-listening-choices.pdf) · [Compare on your phone](docs/LOCAL_DEMOS.md#dashboard) · [Listen blind](docs/LOCAL_DEMOS.md#blind-listening) · [Replay the validation](docs/PHONE_REPLAY.md) · [Earlybird distillation](docs/EARLYBIRD_DISTILL.md) · [Protocol](docs/EARLYBIRD_DISTILL_PROTOCOL.md)

For prerecorded podcasts, start with **Nemotron at 500 ms** for coverage and speed. Try **Tuned 20 ms at 500 ms** if extra mutes are distracting, or **Tuned 20 ms at 250 ms** for a shorter preview. Under [podcast playback rules](docs/PHONE_VALIDATION.md#the-phone-and-the-research-clocks), Original and Tuned muted 755 and 702 of 938 marked words in time at 500 ms, allowing the opening sound. On 8.92 hours of separate conversation they made 54 and 30 distinct cuts entirely outside the marked words. Some labels may be missing. Both detectors are in build 6. The “Safe” and “Accurate” buttons are proposals.

**[How much of Nemotron can we keep?](docs/DEPTH_RESULTS.md)** We distilled both teachers into 16, 12, 8 and 6 speech layers on Modal. The smallest export reached 98.4 MB. At 500 ms it caught 531 words in time within both alert limits, against 741 for Original. Neither 4-bit nor FP16 students retained 95% of the leading count while keeping both alert limits. [All tables](docs/DEPTH_TABLES.md) · [4-bit CSV](artifacts/detection/depth/w4/comparison.csv) · [FP16 CSV](artifacts/detection/depth/w16/comparison.csv) · [See the chart](docs/depth-comparison.svg) · [Compare the four sizes](docs/LOCAL_DEMOS.md#dashboard) · [Hear the edits](docs/LOCAL_DEMOS.md#depth-comparison) · [Replay without training](docs/DEPTH_REPLAY.md)

**[Distilling into Earlybird](docs/EARLYBIRD_DISTILL.md)** Five runs on one Modal GPU produced three [26.3 MB Earlybird settings](models/detection/earlybird-e02/detector.json). Training with Original’s scores added 48 timely catches over the labels-only control at 500 ms. The best development pick still fell 56 short of the 704-word goal under the original research timing. The previous 24.3 MB Earlybird remains a useful comparison. Neither compact model has a measured iPhone speed.

**[Experiment priorities](docs/RESEARCH_IDEAS.md#experiment-priorities)** · [Ideas on your phone](docs/LOCAL_DEMOS.md#dashboard) · [Experiment journal](docs/EXPERIMENT_JOURNAL.md)

## Earlier experiments

The entries below preserve the clocks, comparisons and recommendations from each run. Use [Phone choices](docs/PHONE_VALIDATION.md) for the current recommendations.

**[Can we catch a word in time?](docs/CUTLINE_STORY.md)** · [20 ms experiment](docs/CADENCE20.md) · [Read on the phone](docs/LOCAL_DEMOS.md#cadence) · [Listen privately](docs/LOCAL_DEMOS.md#cadence) · [Tables](docs/CADENCE20_TABLES.md) · [Repeat the test](docs/CADENCE20_REPLAY.md) · [Hugging Face draft](docs/HUGGING_FACE.md)

With the first sound allowed and 10 ms mute precision, checking every 20 ms reached **156, 602 and 700** of 938 targets at 100, 250 and 500 ms of playback delay. The previous leaders reached 102, 597 and 741. Both false-alert counts fell on the original clips. Only the 100 ms gain also held within both limits on the uninterrupted subset. That leaves 782 failures at 100 ms. Keep the current player defaults.

On your phone, open the [Cutline dashboard](docs/LOCAL_DEMOS.md#dashboard) with Tailscale. Pick a delay and tap a group below the dots to highlight gains or losses. **Settings** changes the comparison, alert limits and cut precision.

- [Playback](docs/LOCAL_DEMOS.md#dashboard) shows the continuous recording and shifted clips.
- [Training](docs/LOCAL_DEMOS.md#dashboard) compares the four smaller Nemotrons at three delays and three alert settings. The [private mix](docs/LOCAL_DEMOS.md#depth-comparison) switches models at the same time in the recording. It contains explicit language. [Restart listening](scripts/depth_listen.command) or open `artifacts/detection/depth/listen.html` on the research Mac. The dashboard also retains all five Earlybird runs and the earlier 24-layer training charts.
- [Archive](docs/LOCAL_DEMOS.md#dashboard) compares nine detector settings at the original 20 ms cut precision. Switch between on-time mutes, full mutes and fully audible words. The six earlier studies appear below the chart.
- [Ideas](docs/LOCAL_DEMOS.md#dashboard) lists proposed experiments in priority order. Open an entry for the test and decision rule.
- The local snapshot is at `artifacts/detection/cadence20/dashboard.html` on the research Mac. [Restart the dashboard](scripts/monitor_podcast.command) to make the latest version available on your phone.

Tap **Listen** for a [private comparison](docs/LOCAL_DEMOS.md#cadence) at the selected delay, precision and alert setting. The audio reference is always the prior leader. The 51-second player and eight blind A/B excerpts contain explicit speech. The Mac [launcher](scripts/cadence20.command) restarts the private page. An [audio-free comparison](output/cutline-huggingface/space/index.html) is available separately.

**[Fine-tuning Nemotron on Modal](docs/NEMOTRON_FINETUNE.md)** · [Phone comparison](docs/LOCAL_DEMOS.md#tuned-nemotron) · [Dashboard](docs/LOCAL_DEMOS.md#dashboard) · [Tables](docs/NEMOTRON_FINETUNE_TABLES.md) · [Replay a WAV](docs/NEMOTRON_FINETUNE_REPLAY.md)

Updating all 24 speech layers improved on the frozen encoder at 100, 250 and 500 ms. The main settings missed the previous best at all three delays. At 250 ms a second preset covered 582 of 938 words on time against 589, with 22 / 8 ordinary and similar false alerts against 31 / 15. A separate 10 ms editing check reached 597 against 589. On an uninterrupted subset it covered 54 of 116 against 59 and made one more ordinary false alert. Keep Direct as the 250 ms reference.

On the phone, choose **250 ms** and **Previous matched** under **Tuned alerts**. Switch between **Prior** and **Tuned** to compare the original 20 ms editing rule. The separate [offline review](docs/NEMOTRON_FINETUNE_REPLAY.md#inspect-selected-disagreements-locally) on the Mac includes the 10 ms version on 12 deliberately selected disagreements. Both contain explicit speech.

**[Second classifier on Modal](docs/EARLYBIRD_RECOVERY.md)** · [Listen on Tailscale](docs/LOCAL_DEMOS.md#recovery) · [Training speed and cost](docs/EARLYBIRD_MODAL.md) · [Features](docs/EARLYBIRD_FEATURES.md) · [Run a local WAV](docs/EARLYBIRD_RECOVERY_REPLAY.md)

Compare the original audio, adaptive Earlybird, Earlybird with a second classifier, and Nemotron at 100, 250 and 500 ms. The phone player uses a rendered 51-second mix of real podcast excerpts with explicit speech. The [Mac launcher](scripts/earlybird_recovery.command) restarts the read-only player.

**[Local Earlybird experiment](docs/EARLYBIRD_LOCAL.md)** · [Measurements](docs/EARLYBIRD_LOCAL_TABLES.md) · [Private listening comparison](docs/LOCAL_DEMOS.md#earlybird) · [Mac detector instructions](docs/EARLYBIRD_LOCAL_REPLAY.md)

The Earlybird experiment runs independently of the iPhone app. In the local podcast mix at `artifacts/detection/earlybird-pilot/listen/index.html`, compare the original audio, Nemotron, Earlybird and an adaptive version that can extend the mute. Use **Loop clip** to repeat a passage while switching methods. The recording includes explicit speech.

See the [iPhone model guide](podcasts/Tuned.md) for the listening tradeoffs and the [research dashboard](docs/LOCAL_DEMOS.md#dashboard) for earlier tests.

**[Listen on your phone](docs/LOCAL_DEMOS.md#listening-room)** · [Restart and listening guide](listening/README.md) · [Full results dashboard](docs/LOCAL_DEMOS.md#dashboard)

Connect Tailscale and try Podcast 01 in Safari. Tap A for a 250 ms buffer, B for 500 ms and Original for the unedited speech. Use **A/B presets → First sound vs whole word** to hear the distinction independently of detector timing. The player simulates playback decisions made on the Mac. It contains explicit speech.

## Detection accuracy and speed

**[500 ms replay results](docs/DETECTION_RESULTS.md#single-stream-replay-at-500-ms)** · **[Allowing the first sound](docs/DETECTION_FIRST_SOUND.md)** · **[Latency and predictive context](docs/LATENCY.md)**

On 10,610 podcast clips, a 4-bit Nemotron streaming encoder and a small classifier signaled **736/938 words by 500 ms** using the Staged + text setting. This includes measured computation and queued work on the Mac. The simulated player covered **721** words completely and **112** partly. [The original FP16 version](docs/DETECTION_RESULTS.md#did-compression-cost-accuracy) signaled 742 and covered 724 completely. The simpler 4-bit Blend setting covered 720 completely with 1.93 false alerts per clean hour, down from 2.51. Transfer to calls and read speech was substantially weaker.

The 500 ms figure is an alert deadline from word onset and, in the edit simulation, an actual playback buffer. Past context is separate. On the same 4-bit alerts, 11 arrived by 250 ms and the shorter playback queue could cover 10 words fully. When the first sound may pass and everything after it must be hidden, the [estimated count](docs/DETECTION_FIRST_SOUND.md) rises to **387/938 at 250 ms**. Results depend strongly on automatic phoneme times. In the newly passing single-target clips with one beep, an offline recognizer still identified 6 of 173 previously recognized /f/ words and 51 of 155 other words. Human listening remains untested. A player with decoded recordings can work ahead. Live speech cannot supply those future samples.

[Try a recording](docs/DETECTION.md) · [Live monitor over Tailscale](docs/LOCAL_DEMOS.md#dashboard) · [Saved results](docs/DETECTION_RESULTS.md) · [Protocol](docs/DETECTION_PROTOCOL.md) · [Local detector setup](docs/DETECTION.md#environments-and-local-copies)

These commands use the research environment and a local audio fixture. Supply a WAV you have permission to use if the fixture is absent.

```sh
./scripts/detect.sh balanced apple/Assets/Example.wav
./scripts/detect.sh stagedtext apple/Assets/Example.wav --bits 4
./scripts/detect.sh student apple/Assets/Example.wav
```

The local example is a synthetic clip with explicit language. The two filtered versions in `artifacts/detection/` are `Example-500-staged.wav` and `Example-500-stagedtext.wav`. The latter adds a spelling check. All three can contain explicit speech. The [rendering instructions](docs/DETECTION.md#check-a-500-ms-edit) cover filtering another WAV.

## Earlier podcast masking experiment

The 74,118-parameter MatchboxNet covered 269 of 938 marked words at 500 ms on unseen podcast clips. The original covered 38. Random clean podcast clips had 1.55 false cuts per hour with the newer build. Most marked words still had some audio exposed. Both listening examples contain explicit speech.

[Results and limitations](docs/PODCAST_RESULTS.md) · [Local dashboard](docs/LOCAL_DEMOS.md#dashboard) · [iPhone build and playback](docs/PODCAST_RESULTS.md#core-ml-and-iphone-checks)

On the research Mac, `artifacts/matchbox/` contains the saved `Cutline-progress.html` dashboard, `Cutline-Podcasts.zip` project and the listening pair in `Cutline-Podcasts/Assets/Example.wav` and `naturalvoices/native/Filtered.wav`.

The [podcast training guide](docs/PODCAST.md) covers the retained local data, GPU memory limits, new MatchboxNet fine-tunes and separate iPhone build. [Open the training monitor](scripts/monitor_podcast.command) to follow batch and epoch progress on the Mac or phone. [Scoring rules](docs/PODCAST_PROTOCOL.md) and the [overlap audit](docs/PODCAST_SPLIT_AUDIT.md) describe how real speech is split and counted.

## Cutline with MatchboxNet

The [original local training and iPhone guide](docs/MATCHBOX.md) covers fine-tuning, the Core ML export, a Swift PCM stream, and an [iPhone player](apple/Cutline.xcodeproj). See the [measurements](docs/MATCHBOX_RESULTS.md) before relying on the filter. Both playback tracks may contain explicit speech.

## Original sherpa-onnx prototype

This prototype tests a sub-second profanity-censor pipeline using:

1. sherpa-onnx open-vocabulary keyword spotting on 16 kHz mono PCM;
2. the 160 ms `chunk-8` Zipformer KWS model;
3. a delayed PCM ring buffer; and
4. a 1 kHz beep scheduled over detected word timestamps.

It replays a WAV in streaming chunks and can pace the input in real time. The
report compares each detection with the playout cursor, so a beep is counted as
successful only if the affected samples have not already left the buffer.

The target product path is recorded or streamed media such as podcasts and
songs. The live microphone CLI is an input harness, not the intended source.
When the application controls media decoding, feed decoded PCM to the detector
ahead of the render cursor. Existing player lookahead can satisfy some or all of
the censor window without adding the same amount of user-visible delay.

## Early feasibility result

Sub-second is feasible at **750 ms for detected words**, but the stock model is
not accurate enough to ship unchanged.

- 750 ms met all four detection deadlines in the synthetic positive smoke test.
- 600 ms was marginal: two detections missed their pre-roll deadline by ~60 ms.
- Per-decode CPU inference was roughly 3–10 ms on an M1 Max.
- CPU model startup was ~0.5 seconds and must happen before opening the stream.
- The generic model detected 4 of 6 isolated synthetic profanities.
- It also treated the clean word `dam` as `DAMN`.

The engineering latency target is therefore plausible. Accuracy, accents,
coarticulation, and false positives are the gating work.

## Setup

These steps run the original sherpa-onnx experiment on macOS. The bootstrap script downloads the public Zipformer keyword model from the sherpa-onnx GitHub releases if missing. It needs `uv`, `curl` and about 45 MB for the model and runtime. For the podcast app, use [Cutline Pods setup](podcasts/README.md#model-access).

```sh
./scripts/bootstrap.sh
./scripts/smoke_test_macos.sh
```

The smoke test writes the censored audio and JSON timing report to `artifacts/`.

## Talk to it live

First list the available audio devices:

```sh
.venv/bin/censor-live --list-devices
```

Listen for 30 seconds, print detections as they happen, and save censored audio:

```sh
.venv/bin/censor-live --duration 30
```

To hear the delayed censored stream while speaking, use headphones and add
`--monitor`:

```sh
.venv/bin/censor-live --duration 30 --monitor
```

Use `--input-device 1 --output-device 2` to select device indexes from the
listing. Without `--duration`, the command runs until Ctrl-C. Every run receives
a unique timestamped raw WAV, censored WAV, and JSON report in `artifacts/`.

Automatic retention keeps the newest 8 live sessions for at most 7 days. Older
session bundles are deleted after a run. Preserve a planned evaluation session
indefinitely with:

```sh
.venv/bin/censor-live --duration 30 --keep-for-eval
```

Change the defaults with `--keep-recent` and `--retention-days`, or disable
automatic cleanup with `--no-auto-cleanup`.

Preview cleanup without deleting anything:

```sh
.venv/bin/censor-cleanup
```

Apply it explicitly, or pin an existing session using the ID embedded in its
filename:

```sh
.venv/bin/censor-cleanup --apply
.venv/bin/censor-cleanup --pin 20260906-134700-123
```

The terminal prints the detected keyword, acoustic word range, trailing model
latency, deadline margin, and either `BEEP SCHEDULED` or `STALE REJECTED`.
By default, 350 ms of continuous audio below -35 dBFS resets unfinished keyword
hypotheses. Override this with `--silence-reset-ms` and
`--silence-threshold-db`; use `--silence-reset-ms 0` only for comparison.

Replay the raw WAV through the identical detector and buffer path:

```sh
.venv/bin/censor-poc artifacts/live-SESSION-raw.wav \
  --delay-ms 750 \
  --silence-reset-ms 350 \
  --output artifacts/replay-censored.wav \
  --report artifacts/replay-report.json
```

To evaluate another 16 kHz mono WAV:

```sh
.venv/bin/censor-poc input.wav \
  --delay-ms 750 \
  --chunk-ms 40 \
  --realtime \
  --output artifacts/censored.wav \
  --report artifacts/report.json
```

Pass `--provider coreml` to exercise ONNX Runtime's Core ML execution provider.
On the test Mac it was slower than `--provider cpu` for this 3M-parameter model.

Use `ffmpeg -i input.wav -ac 1 -ar 16000 converted.wav` when conversion is
needed.

## Updating the experiment list

Edit the two tables at the top of [Research ideas](docs/RESEARCH_IDEAS.md). Row order sets priority. Keep each ID stable, link the experiment title to its evidence and record the condition for advancing. Log completed runs and their IDs in the [journal](docs/EXPERIMENT_JOURNAL.md). The dated sections preserve earlier reasoning.

Refresh the private dashboard and its offline copy from the project root, then check the export.

```sh
.trainenv/bin/python scripts/export_experiments.py
.trainenv/bin/python -B -m scripts.nv_dashboard --snapshot artifacts/detection/cadence20/dashboard.html
.trainenv/bin/python scripts/export_experiments.py --check
```

Reload the Ideas tab to see changes. These commands only update local pages and check the export.

## Files

- `src/censor_poc/detector.py`: streaming sherpa-onnx KWS wrapper.
- `src/censor_poc/audio_buffer.py`: bounded delayed PCM buffer and beep writer.
- `src/censor_poc/pipeline.py`: streaming replay and hard deadline accounting.
- `keywords_raw.txt`: editable word list, boost, and trigger thresholds.
- `keywords.txt`: phoneme-token form consumed by the model.
- `docs/RESULTS.md`: measurements and go/no-go criteria.
- `docs/EXPERIMENT_JOURNAL.md`: append-only findings, decisions, and next runs.
- `docs/UTTERANCE_LATENCY_MATRIX.md`: corpus cases and delay measurement plan.
- `docs/IOS_SYSTEM_AUDIO_EXPERIMENTS.md`: source-agnostic and source-aware iOS
  product experiment legs, platform gates, and provider constraints.

## iOS implementation path

There are now two distinct iOS integration paths:

- For media played by our own app, its decoder supplies timestamped PCM before
  audio rendering.
- On iOS 27, a Media Device Extension may publish a remote receiver in the
  normal system output picker, but this path is rejected because the product
  must not require external hardware. Apple does not document a same-phone
  virtual output loopback.
- Detection runs ahead of the render cursor whenever decoded samples are
  available.
- A lock-free circular buffer supplies any lookahead not already provided by
  the player and supports genuinely low-buffer live streams.
- sherpa-onnx's Swift package supplies iOS XCFrameworks and the same KWS API.
- Detection timestamps schedule an in-buffer tone or gain envelope.
- Apple's `SpeechTranscriber` can run separately for captions and audit logs; it
  is not in the censorship deadline path.

Access to decoded PCM is a prerequisite. Media played by this application and
arbitrary output captured from a different application are separate platform
integration cases.

With both external hardware and ScreenCaptureKit's sharing UX excluded, iPhone
currently has no documented public API for a source-agnostic, system-wide audio
interposer. The viable software path is a player or media pipeline we control,
or an explicit integration with a cooperating provider.

Start with ONNX Runtime CPU. On this small streaming model, its Core ML provider
had more overhead than CPU in the Mac test. Core ML is still useful as an ONNX
Runtime execution provider, but Apple's Speech framework does not provide a
customizable low-latency profanity detector.

No LoRA is needed for the open-vocabulary prototype. If the generic model cannot
meet the production recall target, train or fine-tune a small phoneme/keyword
spotter; that is ordinary supervised KWS training, not necessarily LoRA.
