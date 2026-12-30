# Cutline Pods

Cutline Pods is a standalone iPhone podcast player for testing listening and filter controls. It runs on iOS 18 or later. The device build uses your local signing settings. It leaves the Cutline lab app and web demo intact.

The research build uses local listening fixtures and device weights. A fresh checkout excludes recordings, reference marks, device IDs and signing settings. See the [recovery guide](../backups/README.md) for the two Metal exports, and the [listening check](#listening-check) for rebuilding the mix from the retained corpus.

## Choosing a setting

Open **Discover → Detector results**. Choose a delay and tap the button at the bottom to use its leading detector. For podcast coverage, start with **Nemotron · 500 ms**. For the new fine-tune, try **Tuned 20 ms · 250 ms**. [The model guide](Tuned.md) explains the sound checks, text fallback and recorded results.

## Full episode controls

Open **Discover → Real podcast mix** or start a direct RSS episode. Tap the mini player to open **Now playing**.

1. Choose **Bleep** or **Mute**. **Original** bypasses the filter and disables the detector controls.
2. Tap **Nemotron**, **Tuned 20 ms** or **Apple Speech**. All three support 100, 250 and 500 ms. The original Nemotron and Apple Speech also offer 2 s and 3 s. Selecting Tuned while at 2 s or 3 s temporarily selects 250 ms. Switching back restores the longer choice unless you set a different delay. The app preserves your earlier preferences.
3. The top line shows the detector and budget being heard. During **Switching…**, the highlighted choices show your request while already filtered audio plays out. At 1× the queue holds up to 1.6 seconds. A slower model or connection can cause a brief refill. Paused changes apply at the current sample when you resume. Tap **Back 15 seconds** to hear the same passage again.
4. Leave the app or lock the screen while using either Nemotron and the player requests Apple Speech, or MatchboxNet if Apple Speech is unavailable. When the app becomes active it restores the selected detector. The selected lookahead stays in effect. [iOS limits background GPU commands](https://developer.apple.com/documentation/metal/preparing-your-metal-app-to-run-in-the-background). This handoff keeps filtering enabled.

**Lookahead** is the maximum amount of future episode audio that can influence an edit. **Queued** measures already filtered audio waiting for playback. Neither number measures wall-clock latency. The player can analyze prerecorded speech faster than the listening speed. Some short settings will let part or all of a word through. A longer lookahead can cut more nearby speech.

## Compare detectors

Open **Discover → Compare detectors**. The starting view is a saved Mac replay of the 236 real-speech test clips. The three detectors heard the same continuous stream. Tap a detector to switch at the current playhead. Tap the replay arrow to hear the same passage from the start. Green marks the labeled word. Orange marks the simulated edit. Audio can contain explicit language even with the filter on.

- Select **Tuned 20 ms** at 100, 250 or 500 ms. Its recorded edits use the same 20 ms grid as the original lab. The score table and **Different** filter compare it with the original Nemotron. Tap **Apple Speech** to restore the original pair. The 3 s comparison is available for that pair.
- Tap **Clip … of 236 → Different** to find cases where the two edits disagree. Search by word, source or clip number. Use the **Test clips** menu to switch to the separate 51-second mix.
- On a physical iPhone with iOS 26 and the English US speech model, choose **Run on iPhone** for a fresh comparison of the original Nemotron and Apple Speech at normal playback speed. For live tuned inference, use the full episode player. A single clip starts from silence. **Run all 236 on iPhone** keeps continuous context for about 19 minutes. Keep Cutline in the foreground. The latest completed full-set and mix timings are saved locally. An interrupted run leaves the preceding one intact.
- On the full player, **Compare detectors** runs the same pair on up to 30 seconds of direct episode audio at the playhead. This shows the two sets of predicted edits. A user episode has no ground truth to grade. The app keeps the excerpt in memory. The regular player runs one selected detector for the full episode. **Compare a clip** is a separate MatchboxNet delay preview.

See [protocol and paired results](Comparison.md) for the evaluation, the difference between an alert and a complete edit, and instructions to reproduce it.

## Try it

1. Tap **Discover → Real podcast mix** to play 51 seconds of real speech from twelve separate podcast recordings. The unfiltered version contains explicit language. Listen with **Bleep** or **Mute**, then choose **Original** to hear the difference. **Settings → Synthetic sound check** still has the old generated sample.
2. Open **Search** and enter a show title. Follow a show or use **+** to paste a public RSS or Atom feed, Apple Podcasts show or episode, YouTube video or playlist, or Spotify show or episode. Find followed shows under **Library → Shows** and saved provider links under **Library → Saved**.
3. Play an RSS episode and minimize the player to browse. Tap the mini player to seek, change speed, rewind 15 seconds, skip 30 seconds or bookmark the episode. The app remembers your position. The filter panel shows the active detector, lookahead, queued audio and cuts since the last seek or reload.
4. **Compare a clip** pauses the episode and prepares a separate 30-second excerpt starting at the playhead. Tap a marked time to hear the lead-in. Orange bands show the predicted edits. **Done** closes the comparison. Use the mini player to resume.

## What the filter does

**Bleep** and **Mute** process the entire episode as it plays. The player buffers a few seconds of source audio and schedules only checked PCM. Playback can begin as soon as the first checked buffers are ready. This adds a startup wait that depends on the network and device. The amount scanned ahead is measured in seconds of episode audio, independently of the time needed to process it.

- **Nemotron** uses the same bundled 4-bit Metal model, early classifier and text fallback as the paired lab. It consumes the first 20 ms and then contiguous 80 ms steps. The alert at time T mutes or bleeps from T minus the selected budget to T plus 240 ms. Overlapping edits merge. A silent drain at EOF can recover late detections, and never adds audio to the episode. At 3 s this rule can remove several seconds of adjacent speech.
- **Tuned 20 ms** uses the 24 fine-tuned FP16 speech layers and the new streaming classifier. Four staggered histories share one Metal submission. Decisions remain isolated on the source timeline. The app uses a 20 ms safety margin and can extend a cut while the word continues.
- **Apple Speech** is the default on compatible iOS 26 or later devices with the English (US) model. Open **Settings → Full episode filter** to install the model if needed. [SpeechAnalyzer](https://developer.apple.com/videos/play/wwdc2025/277/) recognizes overlapping windows locally with 1.6 s of history and final word timings. Every new edit starts at or after the end of the analyzed prefix minus the selected budget. The shortest three presets check every 250 ms. At 100 ms only the last 100 ms of a new window may be changed retroactively. Padding of up to 320 ms before and 360 ms after a match helps with imprecise word boundaries. The vocabulary includes inflections and common compounds of six English targets.
- **MatchboxNet** is available offline without a download and runs automatically when Apple Speech is unavailable. You can also select it in Settings. The [podcast checkpoint](../docs/PODCAST_RESULTS.md) and a second phonetic checkpoint consume 20 ms blocks using [the shared worker](../apple/Shared/Detector.swift). The app requests CPU and Neural Engine compute on device. The short-delay comparison simulates 100, 250 or 500 ms of available playback delay with MatchboxNet. In that legacy clip tool, **Ahead** uses Apple Speech when available unless you selected MatchboxNet. The edge context of an isolated clip can differ from continuous playback.
- **Original** intentionally plays without filtering via AVPlayer. The app never switches to Original automatically on network or decoding errors. Moving into or out of Original reloads at the current position. Switching between Bleep and Mute uses the same handoff as a detector change. If the selected filter runs out of checked audio it pauses to refill.

The app streams direct HTTPS files using byte ranges. It keeps the header and up to seven further 384 KiB compressed pages in memory. The player caches up to 25 original 400 ms blocks for in-place handoffs. It queues four filtered blocks at 1× and eight at 2×. One decoder and one HTTP connection manager serve the entire run between seeks. Playback uses stereo audio at 48 kHz, or a native 16 kHz for low-rate fixtures. Only the analysis copy is reduced to mono. After a seek, earlier context is decoded and discarded before playback. Deep MP3 seeks can be approximate. Servers without range support, unstable enclosures and unsupported formats may require manually selecting Original. The separate clip comparison has a 12 MiB compressed download limit and a 60-second deadline.

This is a research filter. Explicit speech can get through, and clean speech can be removed. The app uses no microphone or external transcription service. Podcast audio and recognized words stay on the device. See the [model credits](App/Resources/ResearchCredits.txt) and local recording credits in `App/Resources/PodcastSources.txt`. Keep this build for private noncommercial research.

## Listening check

The bundled mix uses recordings tagged CC BY in NaturalVoices. [The builder](Scripts/build-listening-mix.py) verifies the original WAV hashes and license tags, applies gain and short fades, and inserts short gaps between unrelated clips. It selects no recordings by detector scores. The app includes a copy of the reference marks in `Tests/PodcastMix.labels.json` solely for scoring and display. The two recognizers and the filter renderer never receive the marks. To rebuild from the retained local corpus, run `python3 podcasts/Scripts/build-listening-mix.py` from the project root.

### Build 6 on iPhone 17 Pro

The original Nemotron at 500 ms processed the 50.97-second mix in 5.53 seconds. Tuned 20 ms took 13.84 to 14.23 seconds across its three settings. Each of those four passes checked 815,520 stereo frames. The original at 500 ms muted five whole words and parts of two others. Tuned muted four whole words at the same setting, with fewer extra cuts. See [device measurements](Tuned.md#on-the-iphone-17-pro) for the complete comparison and test limits.

The original in the player uses both acoustic checks and a backup transcript. [Removing just that backup](Tuned.md#what-did-the-transcript-contribute) in the 938-word study left the same 741 on-time words. Spelling did help cover parts of late words.

### Build 5 on iPhone 17 Pro

The silent check processed the entire 50.97-second real mix with two seconds of lookahead. Each pass verified all 815,520 frames of both output channels against an independent decoder. Both covered the eight labeled targets. Nemotron made one additional cut with no matching labeled word. The engines apply different edit rules. This short mix illustrates the playback tradeoff. Accuracy on unseen material may differ.

| Full player at 2 s | Processing time | Audio muted | Unmatched cuts |
| --- | ---: | ---: | ---: |
| Apple Speech | 4.62 s | 8.08 s | 0 |
| Nemotron | 4.75 s | 20.16 s | 1 |

A separate pass changed detector or lookahead nine times across all ten combinations, processed every sample in 8.83 seconds and fully covered six of eight targets. This mixes budgets and does not rank the detectors. With the actual AVAudioEngine player running silently at 1×, the first two live changes reached the playhead about 1.28 seconds after selection. That interval reflects the audio already queued for playback. The transport check also exercised a paused change, 1.25× playback, a seek to 32.75 s, rapid changes, background and foreground handoff logic, and a switch at 49.85 s. Playback ended at 50.97 s. The diagnostic uses the bundled recording with no network transfer. The timing and mask report is in `artifacts/podcasts/checks/latest-player.json`.

The same full-episode worker also passed loopback tests on the Mac. Stereo MP3 and M4A streams of 152.91 seconds each passed five midstream changes, with one file’s worth of transfer each. A 1,157.26-second MP3 assembled from the real-speech test set passed seven changes and all 55,548,480 stereo frames. The server sent 18,553,462 bytes for an 18,517,307-byte file. Both caches stayed within bounds. These checks compare each output sample to an independent decoder outside the cuts and to zero within them. They verify continuity and replacement. Measuring word recognition separately requires labels.

### Earlier measurements

For historical comparison, on the iPhone 17 Pro, build 2 used Apple Speech. The first checked block was ready in 234 ms, and all 50.97 seconds took 1.58 seconds to process. The silent diagnostic verified both PCM channels during every mute. It covered 8/8 labeled intervals in the real mix and 5/5 in the synthetic sample, with no extra edits. These timings include local decoding and analysis. Network, speaker and Bluetooth latency are separate.

The Mac exports also covered 8/8 with Apple Speech. The Mac and phone differed by 60 ms at the end of one edit. Their recognition timestamps can differ. On the Mac, MatchboxNet fully covered 1/8 and made one extra cut on the mix, and covered all five words in the synthetic recording. The demo was used during development, so the independent check below is more informative.

[The separate evaluation](Tests/check-podcasts.py) selects 236 other test clips from 176 source recordings, with no recording in common with the demo. It scores an uninterrupted 1,157-second stream with 116 labeled targets, 60 similar-sounding controls and 60 ordinary controls. The source labels are machine-aligned and the mix is deliberately enriched for target words. This measures interval coverage on a fixed research sample. It cannot establish a real-world profanity rate or guarantee that every edit sounds natural.

| Mac check | Fully covered | Partial | Missed | Cuts without a matching label | Processing speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple Speech | 110/116 | 2 | 4 | 3 | 13.5× |
| MatchboxNet pair | 46/116 | 5 | 65 | 3 | 17.6× |

The two partial Apple Speech edits exposed 20 and 40 ms at the start. Unmatched cuts and spillover are different. The Apple Speech masks touched 4.1 seconds of 568 seconds of labeled control speech across 14 clips, including the padding of neighboring edits. The compact masks touched none of the control clips. These are single-run Mac measurements without network delays. That older test evaluates final word timestamps. Its results are separate from the timed stream in Compare detectors.

## Providers

| Source | Default behavior | Optional setup |
| --- | --- | --- |
| Podcasts | [Apple directory](https://performance-partners.apple.com/search-api) search and charts, public feeds, local follows, bookmarks, history and playback | None |
| YouTube | Saved links play through the visible [YouTube IFrame Player API](https://developers.google.com/youtube/iframe_api_reference). Keyword search opens YouTube. | For in-app search, enter an iOS-restricted [YouTube Data API v3](https://developers.google.com/youtube/v3/getting-started) key under **Settings → YouTube & Spotify**. |
| Spotify | Saved podcast links use the [Spotify iFrame API](https://developer.spotify.com/documentation/embeds/references/iframe-api). Keyword search opens Spotify. | The [Spotify iOS SDK](https://developer.spotify.com/documentation/ios/getting-started) supports optional sign-in and App Remote. Use the public client ID and register the iOS bundle ID and redirect URI shown below. |

Spotify setup uses the redirect URI `cutlinepods://spotify-callback` and the bundle ID you configured for the app. After saving your public client ID, choose **Sign in to Spotify** for in-app search. The optional **Play with Spotify Remote** button requires Spotify on the phone. Spotify’s [Development Mode](https://developer.spotify.com/blog/2026-02-06-update-on-developer-access-and-platform-security) requires a Premium account. Leave all credentials blank for the basic player. Never put a client secret into the app. The YouTube key uses the device-only iOS keychain, the public client ID uses app preferences, and Spotify authorization tokens stay in memory.

The provider controls availability, sign-in, ads and playback restrictions. Each provider screen also offers a direct link. The app does not extract or filter audio from these players. Podcast publishers and provider pages receive the requests needed to load their content. Follows, saved links and listening history are local to the app. The feed list displays up to 200 playable episodes per show and prefers HTTPS.

## Build and install

The project uses Xcode 26 and SwiftUI. Run these commands from the project root that contains `podcasts/` and `apple/`.

```sh
podcasts/Scripts/prepare-sdk.sh
open podcasts/CutlinePods.xcodeproj
```

The device build includes both local Metal exports in `artifacts/podcasts/paired`. The original is 399 MB and the tuned model adds 1.18 GB. The [rebuild instructions](Tuned.md) use the retained weights. The simulator supports saved replays without either weight file. The SDK script verifies and reuses the pinned Spotify iOS 5.0.1 download under `artifacts/podcasts/SDK`. Xcode embeds and signs the matching device or simulator framework. No service account is required to build the app.

For signing, create `Config/Local.xcconfig` next to `Base.xcconfig`. Set `DEVELOPMENT_TEAM` to your own Apple development team and `CUTLINE_BUNDLE_ID` to your registered identifier. For the installer, put the paired iPhone's CoreDevice ID on one line in `Config/Device.local` or export `CUTLINE_DEVICE_ID` in Terminal. Git ignores both local files. Use `xcrun devicectl list devices` to identify the appropriate phone.

Run [Install.command](Scripts/Install.command) from the project root or open it in Finder. The phone must be unlocked and available over Wi-Fi or USB. The script checks the connection, builds with the existing development team, verifies the app and embedded framework signatures, packages a device-specific development IPA, installs, checks the app list and launches. It does not uninstall an existing copy or erase its library.

If macOS denies signing, open Keychain Access on the Mac and check the login keychain. Authorize any development-signing prompt locally. Keep passwords out of source files and chat. The script records Xcode output in `artifacts/podcasts/checks/install-build.log`. A successful signed build writes `artifacts/podcasts/CutlinePods.ipa`.

## Verification

```sh
podcasts/Scripts/check.sh
podcasts/Scripts/check.sh --live
podcasts/Scripts/check.sh --streams
podcasts/Scripts/check.sh --playback --long
podcasts/Scripts/check.sh --player
podcasts/Scripts/check-tuned.sh
podcasts/Scripts/check-full.sh "$CUTLINE_DEVICE_ID"
python3 podcasts/Scripts/package-mix.py
podcasts/Scripts/check.sh --human
podcasts/Scripts/paired-replay.sh --verify
podcasts/Scripts/paired-replay.sh --native
podcasts/Scripts/paired-replay.sh --episode
CUTLINE_CHECK_PAIR=1 podcasts/Scripts/Install.command
CUTLINE_CHECK_MIX=1 podcasts/Scripts/Install.command
CUTLINE_SIMULATOR="your-simulator-UUID" podcasts/Scripts/check.sh --ui
```

The default checks exercise feed parsing, URL validation and library persistence. The live checks query the Apple directory, public RSS feeds and Spotify metadata. Stream checks use FFmpeg, synthetic speech and an ephemeral loopback-only range server. They compare MP3 and M4A reads with local reference passages, including deep seeks. The playback check validates stereo channel balance, sample replacement, unchanged audio outside masks, scanner lookahead, cancellation, EOF, seeking, rejection of unsupported byte ranges and queue bounds. It exports the original-duration Bleep and Mute WAVs into `artifacts/podcasts/`. The long option tests continuous MP3 and M4A playback for nearly 17 minutes of source audio each. The human check needs the existing local NaturalVoices corpus and installed Apple English assets. No command trains a model.

The packaging script checks all exported WAV lengths and the contents of each labeled target and control before creating `artifacts/podcasts/Cutline-Listening-Mix.zip`. Run it after the playback check on a Mac with the Apple English assets.

The **--player** check runs the same full-episode worker across the ten original Nemotron and Apple Speech combinations on the Mac. It then changes settings in the middle of loopback stereo MP3 and M4A streams and checks unchanged samples, edit locations, byte ranges, memory and duration. Add **--long** for the full 19-minute real-speech fixture in each format. The **check-tuned.sh** check adds all three tuned settings, original-to-tuned switches and a comparison against the saved research scores. The **check-full.sh** device check runs all three tuned settings, the original model at 500 ms, the two-second presets and a combined stream, then drives an isolated silent player through changes, pause, seek, background policy and EOF. The background policy test invokes the handoff directly. It does not lock the phone.

The optional paired installer check opens the comparison and runs both detectors silently on the real mix. The earlier mix check measures the normal filter on the real and generated fixtures. Both retrieve only their own temporary timing report via Xcode. The Mac grades the predicted edits against local labels. Normal launches skip these checks.

UI tests use a temporary library, muted sample playback and live provider pages. They leave real account sign-in and audible provider playback to device testing.
