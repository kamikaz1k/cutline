# Cutline listening guide

For the current **TinyASR · 3 s** podcast player, see [Cutline Pods](../podcasts/README.md#prepare-a-mac) and [the listening comparison](../docs/PODCAST_PLAYBACK.md). This guide covers the earlier experiment.

## Second-classifier comparison

Turn on Tailscale, then open the [51-second recovery test](../docs/LOCAL_DEMOS.md#recovery) in Safari. It contains explicit speech. Tap a changed clip and switch between **Verifier**, **Adaptive** and **Nemotron** while listening. Try clip 6 at 250 ms and clip 4 at 500 ms. Listen for any identifiable word beyond the first sound and for nearby clean speech that disappears. The changed-clip markers measure a difference in edited duration. A longer mute can be excessive.

**Test method** changes the fourth button and selects it. The choices include four verifier settings, an independent direct head, waiting one more 80 ms update and a separate classifier using Nemotron layers 16 and 24. **Adaptive** always returns to the same Earlybird baseline. The difference markers compare the chosen method with Adaptive even when you switch to Original. **Export WAV** saves just the selected version.

The page replays previously computed decisions at the same position. The [dashboard](../docs/LOCAL_DEMOS.md#dashboard) covers all 10,610 test clips. Reopen [the recovery launcher](../scripts/earlybird_recovery.command) on the Mac if the page is unavailable after a restart. The smaller original listening room below has different controls.

[Open the demo](../docs/LOCAL_DEMOS.md#listening-room) · [Open the research dashboard](../docs/LOCAL_DEMOS.md#dashboard) · [First-sound study](../docs/DETECTION_FIRST_SOUND.md)

Turn on Tailscale on both devices and open the demo in Safari. Keep the Mac awake while loading clips or analyzing audio. The page uses HTTP on the Mac’s Tailscale address, so Safari can show **Not Secure**. The demo has no public endpoint. It is for private listening and plays explicit speech.

## A five-minute test

Direct comparisons open on a specific clip without altering your saved pair. Try [250 vs 500 ms](../docs/LOCAL_DEMOS.md#listening-room), [first sound vs whole word](../docs/LOCAL_DEMOS.md#listening-room), [99 vs 250 ms](../docs/LOCAL_DEMOS.md#listening-room) or [Staged vs Blend on Podcast 12](../docs/LOCAL_DEMOS.md#listening-room). Explicitly changing a setting saves your choice.

1. Start with **Podcast 01**. Tap **A** for 250 ms, **B** for 500 ms and **Original** for the unedited clip. Each tap replays from the beginning. The triangle pauses or resumes. The outer skip buttons change clips. Scrub the waveform or use **Replay cut** to start 650 ms before the edit. Successive taps move through the edits. Speed cycles between 1×, 0.75× and 0.5×.
2. To hide the settings on a fresh excerpt, tap **Blind test** before listening to the original. One of your settings plays on a randomly selected podcast clip. You can rate it, compare both outputs, or move on without seeing the answer. The player prefers clips unheard in this tab and avoids previously rated versions when possible. Repeat exposure can make a word easier to guess.
3. Choose **A/B presets → First sound vs whole word**. A keeps the estimated first phoneme and B masks the full estimated word. These are reference edits. They use offline timing labels, so they isolate how much the opening sound reveals. Try the **/f/** group in the clip picker.
4. Compare actual streaming decisions with **99 vs 250 ms**, **250 vs 500 ms**, **Staged vs blend**, **Staged vs direct**, **4-bit vs FP16** or **4-bit vs distilled**. Choose **Bleep vs mute** to hold timing constant. Each output can also be adjusted independently. The preset menu resets both outputs. **A ≠ B** lists clips for which the two current settings make different edits.
5. Test false positives too. With default settings, Podcast 06 has a cut on speech without any marked target. Podcast 24 is an unedited clean control. Podcast 12 illustrates an alert in Staged + text that Blend skips. Podcasts 21 and 28 each contain two marked targets.

## Reading and rating an edit

The orange waveform regions show replaced samples. **Inspect timing** shows the playback buffer, estimated word and first-sound boundaries, edits, and measured detector decisions. At 250 ms in Podcast 01, the word is estimated at 1,680–2,080 ms and /f/ ends near 1,820 ms. The cut begins at 1,800 ms, leaving about 120 ms of the opening sound. At 500 ms the cut starts at 1,560 ms. Automatic boundaries can be wrong. A listener may recognize a word from the rest of the sentence.

| Rating | Interpretation |
| --- | --- |
| Nothing | No target is audible. |
| First sound | Only an isolated opening sound came through. |
| Heard word | I could recognize the word. |
| Wrong cut | The filter interrupted innocent speech. |

Rate the clip as a whole. Tap again outside blind mode to undo. Use the chart button next to **My audio** to compare counts for the same clips rated under A and B. The separate all-ratings totals can include different clips. A vote is keyed by clip, detector, delay and replacement sound. A second vote for that combination replaces the first. Ratings are local to this browser and address, and can be exported as CSV. The CSV includes an opaque clip ID, settings, blind flag, response and timestamp. It contains no audio, transcript or filename.

These are **32 deliberately chosen test excerpts** with 30 marked target occurrences, including four unmarked controls. They illustrate differences and failure modes. Use the [full evaluation](../docs/DETECTION_RESULTS.md) for aggregate performance on the 938 targets.

## Try an audio file

Save a short recording to Files, then select **My audio**. Choose a browser-readable recording such as M4A, MP3 or WAV, 0.25–60 seconds, up to 12 MiB. Only **Analyze on Mac** sends audio. Safari decodes and converts it to mono 16 kHz PCM first. The Mac runs the local 4-bit and FP16 streaming models and the small CPU detector with their decision rules. It returns event times and processing costs. Offline reference edits require labels, so only detector outputs are available for imports.

The Mac handles one analysis at a time, with a 150-second process limit. Models are loaded only for that job. Closing the dialog stops waiting, though a job already sent can run to completion. The app writes no recording to disk. Remove the import under **My audio**, replace it, or reload the tab. Its ratings remain until cleared.

## What the delay means

A, B and Original are local WAV playbacks. The phone does not run inference, intercept other apps or impose the selected delay on the Play button. The number is the simulated playback buffer available to act on a decision. It is separate from model history and from how long it takes to analyze a file.

The player uses the same 20 ms playback blocks, 20 ms scheduling margin, 500 ms maximum backward reach and 240 ms forward reach as the [research player](../detection/first_sound.py). It includes recorded inference time and queued work, merges overlapping cuts, and replaces affected samples with silence or an 800 Hz tone with 5 ms ramps. The default Staged + text rule uses a 4-bit Nemotron streaming encoder, a trained classifier and a spelling fallback. The eight output settings share three underlying model variants. They are not eight independent training runs.

## Starting and stopping the Mac services

- The [Earlybird comparison](../docs/LOCAL_DEMOS.md#earlybird) is a separate 51-second mix of 12 clips. It includes explicit speech. Switch methods without moving playback, or loop a single clip. It needs no uploads or inference. Open [earlybird_compare.command](../scripts/earlybird_compare.command) on the Mac to restart it over Tailscale. The [replay instructions](../docs/EARLYBIRD_LOCAL_REPLAY.md#compare-on-test-speech) explain how to build `artifacts/detection/earlybird-pilot/listen/index.html` for offline listening. The page contains private audio.
- Open [listen.command](../scripts/listen.command) in Terminal to start the player. It prints the current URL. Keep its window open. Press Control-C in that window to stop it.
- The separate read-only study dashboard can be restarted with [monitor_podcast.command](../scripts/monitor_podcast.command). Its bookmarked address uses port 8767. The listening app uses 8768.
- The demo binds only to the Mac’s Tailscale IPv4 address. It accepts the Mac and same-owner iOS addresses reported by Tailscale at startup. Restart it after adding a new phone. No router settings, login items or sharing rules are required.
- The Mac needs the retained project data, local weights and Python environments. Analysis defaults to `../lfm-audio-inference-lab/.venv/bin/python`. Override the worker path with `CUTLINE_MLX_PYTHON`. The playback server uses the project’s `.trainenv`.

The [library builder](library.py) verifies the held-out manifest, source PCM hashes, recording tags, and replay audit before assembling a local index. The recordings stay in the retained research corpus. The server supplies only the selected excerpts by opaque number, the minimal timing manifest and allowlisted UI files. It does not serve the research directory. Excerpts are trimmed and resampled from Du et al., [NaturalVoices](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h/tree/cf8532b9fa1875eada6af5d76bd39c882c8ed90b), using the [CC BY entries](https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv) in the project's audio table. Source recording and clip IDs appear under **Inspect timing**. See the [local research protocol](../docs/PODCAST_PROTOCOL.md).

## Rebuild and verify

Run at the project root. The test server uses a temporary loopback port. The full audio check requires the retained files and Node.js.

```sh
.trainenv/bin/python -m listening.library
.trainenv/bin/python -m pytest -q listening
node --test listening/engine.test.js
.trainenv/bin/python -m listening.serve --local --port 8770
```

The independent comparison checks 2,176 outputs for the 32 excerpts across eight detector settings, four buffers, two reference edits and two sounds. It also replays the 256 detector bleeps at 500 ms through the original playback queue. The tests use no outside inference service.
