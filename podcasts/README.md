# Cutline Pods

Cutline Pods plays podcasts on iPhone and filters strong language as you listen. It runs on iOS 18 or later. With the signed app installed, you can start listening immediately. Both Nemotron models come with the app. You do not need a Hugging Face login, API keys or a separate model download.

**Building from GitHub?** [Download both iPhone models](#prepare-a-mac) with one command. The [public model repository](https://huggingface.co/kamikaz1k/cutline-pods) holds the release files. The [comparison Space](https://huggingface.co/spaces/kamikaz1k/cutline) explains the experiments.

## Try it

1. In **Discover**, tap **Play latest** or tap a show to view its episodes. An unfinished episode appears here with **Resume** the next time you return.
2. Use **Search** for a show or host. Use **+** to paste a public RSS or Atom feed, Apple Podcasts link, YouTube video or playlist, or Spotify show or episode.
3. Follow a show or bookmark an episode to find it in **Library**. Tap the mini player to return to **Now Playing**. You can change speed, rewind 15 seconds, skip 30 seconds or seek.

## Try the podcast sample

In a build with the [optional recording](#install-the-podcast-sample), open **Settings → Advanced → Real podcast mix**. The 51-second sample contains eight excerpts with explicit words and four clean excerpts that sound similar. It plays offline through the selected detector at its saved lookahead. There are no prerecorded bleeps or supplied word positions.

- Tap **Bleep**, **Mute** or **Off**, then **Replay sample** to compare the same passage. Off plays the original explicit recording. The sample starts filtered even if your usual setting is Off. Changing the sound in the sample leaves your episode preference alone.
- While listening to an episode, open **Now Playing → ••• → Advanced controls → Play podcast sample**. **Back to episode** restores your position and whether you were playing or paused. The sample stays out of listening history.
- For the recording credits, open **Settings → Credits & licenses**. For a new checkout, see [Install the podcast sample](#install-the-podcast-sample).

## Choosing a setting

Use **Language filter** in **Settings** or **Now Playing**. **Bleep** plays a tone over detected words. **Mute** leaves silence. **Off** plays the original audio. The app remembers your choice.

On a fresh phone install, **Bleep** uses **Nemotron · 500 ms**. The filter covers direct podcast audio. Some explicit words can still get through, and the filter can cover clean speech. YouTube and Spotify use their own players and always play unfiltered.

## Full episode controls

- **Settings → Advanced** contains the detector, lookahead and **Detector results & presets**. New installs start with **Nemotron · 500 ms · Bleep**. To return to a detector’s starting delay, select it and tap **Use suggested** if you have changed the delay.
- **Now Playing → More options (•••) → Advanced controls** reveals the detector, lookahead and playback diagnostics for the current episode. Tap **Hide** to return to the listening view. Changes persist across episodes. In builds with the optional compact models, **Compare a clip** pauses playback for a separate MatchboxNet comparison of up to 30 seconds. The main filter runs for the full episode.
- Each detector remembers its own lookahead across episodes and launches. **Nemotron** starts at **500 ms**, **Tuned 20 ms** at **250 ms**, and **Apple Speech** at **2 s**. The 20 ms in the name is the time between checks. Tuned offers 100, 250 and 500 ms of lookahead. Other detectors also offer 2 and 3 s. An upgrade keeps the last valid delay for the previously selected detector.
- For prerecorded podcasts, Apple Speech can read ahead to finish a phrase before you hear it. **Compare detectors** uses one shared delay for a fair test on the same clip. Its live-stream scores and settings are separate from episode playback.
- When you lock your phone or leave the app, either Nemotron hands off to Apple Speech if its English model is ready. [iOS limits background GPU commands](https://developer.apple.com/documentation/metal/preparing-your-metal-app-to-run-in-the-background). Without a background detector, filtered playback pauses. Reopen the app and tap Play to continue with your selection. Research builds with MatchboxNet can use it as a fallback.

**Lookahead** limits how much future episode audio can inform a cut. **Queued** is audio already filtered and waiting to play. During a switch the app plays the checked audio first, then updates the active detector display. Neither value measures startup time. See the [listening tradeoffs](../docs/PHONE_VALIDATION.md) and [model guide](Tuned.md).

## Inspect the Apple transcript

During an episode, use **Bleep** or **Mute** and open **Now Playing → ••• → Advanced controls**. Choose **Apple Speech**, then tap **Show** next to **Apple transcript**. If Apple Speech needs its English model, install it under **Settings → Advanced** first.

Play through the audio already queued. The card follows the current playback position and shows the words Apple returned, the time range it read, any matched terms and the portion actually edited. The windows overlap, so you may see the same words more than once. Use the arrows to step through about 15 seconds of recent decisions and **Follow playback** to catch up. Hiding the transcript, switching detectors, minimizing the player or leaving the app clears this history. This view uses the filter’s own output and displays uncensored words.

For a new **Compare detectors** run, expand **Apple transcript** once the run completes. **Alerts** shows the wording that triggered a cut, **Updates** steps through tentative and final results, and **Final** shows the settled phrases. Tap an alert or phrase to reposition playback. The text is kept in memory for the comparison and excluded from saved scores. Older replays have alert times only.

## Compare detectors

The optional [research build](#optional-listening-tests) adds **Settings → Advanced → Compare detectors**. The starting view is a saved Mac replay of the 236 real-speech test clips. The three detectors heard the same continuous stream. Tap a detector to switch at the current playhead. Tap the replay arrow to hear the same passage from the start. Green marks the labeled word. Orange marks the simulated edit. Audio can contain explicit language even with the filter on.

- Select **Tuned 20 ms** at 100, 250 or 500 ms. Its recorded edits use the same 20 ms grid as the original lab. The score table and **Different** filter compare it with the original Nemotron. Tap **Apple Speech** to restore the original pair. The 3 s comparison is available for that pair.
- Tap **Clip … of 236 → Different** to find cases where the two edits disagree. Search by word, source or clip number. Use the **Test clips** menu to switch to the separate 51-second mix.
- On a physical iPhone with iOS 26 and the English US speech model, choose **Run on iPhone** for a fresh comparison of the original Nemotron and Apple Speech at normal playback speed. For live tuned inference, use the full episode player. A single clip starts from silence. **Run all 236 on iPhone** keeps continuous context for about 19 minutes. Keep Cutline in the foreground. The latest completed full-set and mix timings are saved locally. An interrupted run leaves the preceding one intact.
- In **Now Playing → More options → Advanced controls**, **Compare detectors** runs the same pair on up to 30 seconds of direct episode audio at the playhead. This shows the two sets of predicted edits. A user episode has no ground truth to grade. The app keeps the excerpt in memory. The regular player runs one selected detector for the full episode. **Compare a clip** is a separate MatchboxNet delay preview.

See [protocol and paired results](Comparison.md) for the evaluation, the difference between an alert and a complete edit, and instructions to reproduce it.

The short [real podcast mix](#try-the-podcast-sample) is separate from this research comparison. The optional **Synthetic sound check** uses generated voices. Both contain explicit language.

## What the filter does

**Bleep** and **Mute** process the entire episode as it plays. The player buffers a few seconds of source audio and schedules only checked PCM. Playback can begin as soon as the first checked buffers are ready. This adds a startup wait that depends on the network and device. The amount scanned ahead is measured in seconds of episode audio, independently of the time needed to process it.

- **Nemotron** uses the same bundled 4-bit Metal model, early classifier and text fallback as the paired lab. It consumes the first 20 ms and then contiguous 80 ms steps. The alert at time T mutes or bleeps from T minus the selected budget to T plus 240 ms. Overlapping edits merge. A silent drain at EOF can recover late detections, and never adds audio to the episode. At 3 s this rule can remove several seconds of adjacent speech.
- **Tuned 20 ms** uses the 24 fine-tuned FP16 speech layers and the new streaming classifier. Four staggered histories share one Metal submission. Decisions remain isolated on the source timeline. The app uses a 20 ms safety margin and can extend a cut while the word continues.
- **Apple Speech** is optional on supported devices running iOS 26 or later. Install the English (US) speech model from **Settings → Advanced** if needed. This separate Apple download is only for Apple Speech. [SpeechAnalyzer](https://developer.apple.com/videos/play/wwdc2025/277/) recognizes overlapping windows locally with 1.6 s of history and final word timings. Every new edit starts at or after the end of the analyzed prefix minus the selected budget. Build 9 checks every 100 ms at 100 ms lookahead and every 250 ms at 250 and 500 ms. The 100 ms preset can require more processing than the phone can sustain at high playback speeds. Padding of up to 320 ms before and 360 ms after a match helps with imprecise word boundaries. The vocabulary includes inflections and common compounds of six English targets.
- **MatchboxNet** is optional and appears only in builds that include its private Core ML files. It takes over during background playback when Apple Speech is unavailable. You can also select it in **Settings → Advanced**. The [podcast checkpoint](../docs/PODCAST_RESULTS.md) and a second phonetic checkpoint consume 20 ms blocks using [the shared worker](../apple/Shared/Detector.swift). The app requests CPU and Neural Engine compute on device. The short-delay comparison simulates 100, 250 or 500 ms of available playback delay with MatchboxNet. In that legacy clip tool, **Ahead** uses Apple Speech when available unless you selected MatchboxNet. The edge context of an isolated clip can differ from continuous playback.
- **Off** (called **Original** in the comparison tools) plays without filtering via AVPlayer. The app never switches to Off automatically on network or decoding errors. Moving into or out of Off reloads at the current position. Switching between Bleep and Mute uses the same handoff as a detector change. If the selected filter runs out of checked audio it pauses to refill.

The app streams direct HTTPS files using byte ranges. It keeps the header and up to seven further 384 KiB compressed pages in memory. The player caches up to 25 original 400 ms blocks for in-place handoffs. It queues four filtered blocks at 1× and eight at 2×. One decoder and one HTTP connection manager serve the entire run between seeks. Playback uses stereo audio at 48 kHz, or a native 16 kHz for low-rate fixtures. Only the analysis copy is reduced to mono. After a seek, earlier context is decoded and discarded before playback. Deep MP3 seeks can be approximate. Servers without range support, unstable enclosures and unsupported formats may require manually selecting Off. The separate clip comparison has a 12 MiB compressed download limit and a 60-second deadline.

This is a research filter. Explicit speech can get through, and clean speech can be removed. The app uses no microphone or external transcription service. Podcast audio and recognized words stay on the device. See the [model credits](App/Resources/ResearchCredits.txt) and **Settings → Credits & licenses** for attributions, including any packaged recording credits. Keep this build for private noncommercial research.

## Listening check

The short podcast sample uses recordings tagged CC BY in NaturalVoices. [The builder](Scripts/build-listening-mix.py) verifies the original WAV hashes and license tags, applies gain and short fades, and inserts short gaps between unrelated clips. It selects no recordings by detector scores. The builder writes reference marks locally to `Tests/PodcastMix.labels.json` for scoring and display. The two recognizers and the filter renderer never receive the marks. To rebuild from the retained local corpus, run `python3 podcasts/Scripts/build-listening-mix.py` from the project root.

### Build 11 for listeners

This build restored the 51-second sample and credits to **Settings → Advanced** and added an entry in the player’s **Advanced controls**. The signed package contains the original recording, unchanged from a fresh rebuild of the 12 excerpts. The larger benchmark, answer keys, saved predictions and synthetic example stay out of a normal install.

Installation on iPhone 17 Pro retained Nemotron, 500 ms and Bleep. Simulator checks covered filtered playback, replay, seeking, the source credits, trying the sample during a regular episode and restoring that episode’s exact paused position and sound. These are player checks. The accuracy measurements below come from earlier runs.

### Build 9 and Apple Speech

On the 51-second mix at 500 ms, the original timed iPhone comparison found all eight target words with Apple Speech. The first alerts arrived 554 to 1,428 ms after onset, so none met the 500 ms deadline. A separate Mac run through the podcast player fully covered seven of eight at 500 ms. These two tests use different clocks and edit rules. See [how to interpret the comparison](Comparison.md#what-the-apple-score-measures).

### Build 8 for listeners

Build 8 included both Nemotron exports and both compact Core ML models. It excluded the research mix, sample recordings, source list and saved replays. An in-place installation on iPhone 17 Pro retained Nemotron, 500 ms and Bleep.

All 12 simulator checks for the standard build passed. They cover Discover, large text, search, RSS and Apple links, provider pages, listening preferences, live playback, Resume and advanced controls. The simulator uses the fallback detector. The most recent physical-device playback measurements are from build 7.

### Build 7 on iPhone 17 Pro

The silent player opened the bundled mix on **Nemotron · 500 ms** with Bleep selected, before any detector changes. All 18 transport checks passed, covering live switches, pause, seek, simulated background handoff, restoration and playback through the final sample. The test player used a temporary library. The saved detector, lookahead and Bleep setting survived a relaunch and the test.

In a separate timed pass, Nemotron scanned the 50.97-second mix in 4.99 seconds (10.2× real time). Tuned at 500 ms took 12.34 seconds (4.1×). All four comparable passes used the same cut intervals as build 6. This short check measures speed and playback behavior. Use the [938-word study](Tuned.md#how-to-read-the-numbers) to compare coverage.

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
| YouTube | Saved links play through the visible [YouTube IFrame Player API](https://developers.google.com/youtube/iframe_api_reference). Keyword search opens YouTube. | For in-app search, enter an iOS-restricted [YouTube Data API v3](https://developers.google.com/youtube/v3/getting-started) key under **Settings → Advanced → YouTube & Spotify**. |
| Spotify | Saved podcast links use the [Spotify iFrame API](https://developer.spotify.com/documentation/embeds/references/iframe-api). Keyword search opens Spotify. | The [Spotify iOS SDK](https://developer.spotify.com/documentation/ios/getting-started) supports optional sign-in and App Remote. Use the public client ID and register the iOS bundle ID and redirect URI shown below. |

Open **Settings → Advanced → YouTube & Spotify**. Spotify setup uses the redirect URI `cutlinepods://spotify-callback` and the bundle ID you configured for the app. After saving your public client ID, choose **Sign in to Spotify** for in-app search. The optional **Play with Spotify Remote** button requires Spotify on the phone. Spotify’s [Development Mode](https://developer.spotify.com/blog/2026-02-06-update-on-developer-access-and-platform-security) requires a Premium account. Leave all credentials blank for the basic player. Never put a client secret into the app. The YouTube key uses the device-only iOS keychain, the public client ID uses app preferences, and Spotify authorization tokens stay in memory.

The provider controls availability, sign-in, ads and playback restrictions. Each provider screen also offers a direct link. The app does not extract or filter audio from these players. Podcast publishers and provider pages receive the requests needed to load their content. Follows, saved links and listening history are local to the app. The feed list displays up to 200 playable episodes per show and prefers HTTPS.

## Build and install

### Model access

**Listeners** get both Nemotron detectors inside the installed iPhone app. The phone never needs a Hugging Face account or a model server. Apple Speech has its own optional download from Apple.

**Developers** get source, the Xcode project, license notices and the release checksums from GitHub. The [public Cutline Pods repository](https://huggingface.co/kamikaz1k/cutline-pods/tree/main) supplies the iPhone weights without a sign-in. No training data, raw checkpoints, prediction archive, Modal account or Python packages are required. Generic Nemotron weights lack the player's classifier and decision rules.

| Detector | Files | Availability |
| --- | --- | --- |
| Nemotron | `NemoStream.bin` and `NemoStream.json`, about 399 MB | Bundled on iPhone. Default at 500 ms with Bleep. |
| Tuned 20 ms | `NemoRapid.bin` and `NemoRapid.json`, about 1.18 GB | Bundled on iPhone. Select under Advanced. Starts at 250 ms. |
| Apple Speech | English (US) speech model from iOS | Optional on supported devices with iOS 26 or later. Install from Settings → Advanced for background filtering. |
| MatchboxNet | `Redactor.mlpackage`, `Phonetic.mlpackage` and `MFCC.bin` | Optional research fallback. Excluded from the public model release. The build verifies the complete set if present. |

### Prepare a Mac

Use Xcode 26, Python 3.9 or later, Git and curl. From a new terminal, clone the project and download the models. If you already have the project, run the last command from its root.

```sh
git clone https://github.com/kamikaz1k/cutline.git
cd cutline
podcasts/Scripts/prepare-models.sh --restore
```

The helper downloads about 1.58 GB to `artifacts/podcasts/paired/` from the [pinned release](Release/revision.txt). It verifies each file against the [SHA-256 manifest](Release/manifest.json) before installing it. Git already supplies the matching `NemoRapid.json`. Repeating the command skips verified files. If an existing file differs, move that file aside and try again. Use `podcasts/Scripts/prepare-models.sh --check` for an offline integrity check.

Keep the [NVIDIA license](App/Resources/NVIDIA-License.txt) and [attribution](Release/Notice.txt) with the exports. See [promoting a new model](Release/Promote.md) for the release procedure.

Simulator builds omit both Metal exports. Use the simulator for browsing and settings. Filtering needs an available speech model there. Use a physical iPhone to evaluate the two Nemotron options.

### Install the podcast sample

The real 51-second sample and its credits are still in the original signed listening build. The recordings stay separate from both public repositories. A fresh build can filter any direct podcast episode without the sample. If you have an authorized copy of `Cutline-Podcast-Sample.zip`, restore just the two sample files before building.

```sh
python3 podcasts/Scripts/prepare-sample.py --restore /path/to/Cutline-Podcast-Sample.zip
python3 podcasts/Scripts/prepare-sample.py
```

The installer also looks for the ZIP under `artifacts/podcasts/` when either file is missing. It checks both files against their SHA-256 values before building and again inside the signed app. Existing files with different contents are left alone. If the sample is entirely absent, the installer prints a warning and the app hides the two sample buttons.

On the original research machine, [rebuild the mix](#listening-check) from the retained recordings if needed. Run `python3 podcasts/Scripts/prepare-sample.py --pack artifacts/podcasts/Cutline-Podcast-Sample.zip` to make a local recovery copy. The ZIP contains only the unfiltered WAV and credits. It excludes labels, predictions, other recordings and personal data from the device.

### Run on an iPhone

```sh
podcasts/Scripts/prepare-sdk.sh
open podcasts/CutlinePods.xcodeproj
```

The SDK script verifies and reuses the pinned Spotify iOS 5.0.1 download under `artifacts/podcasts/SDK`. Xcode embeds the appropriate device or simulator framework. No Spotify or YouTube account is required for podcast playback.

For signing, create `podcasts/Config/Local.xcconfig` next to `Base.xcconfig`. Set `DEVELOPMENT_TEAM` to your own Apple development team and `CUTLINE_BUNDLE_ID` to your registered identifier. For the installer, put the paired iPhone’s CoreDevice ID on one line in `podcasts/Config/Device.local` or export `CUTLINE_DEVICE_ID` in Terminal. Git ignores both local files. Use `xcrun devicectl list devices` to find the phone.

Run the following command with the iPhone unlocked and reachable over Wi-Fi or USB. The installer checks model files locally and builds the signed Release configuration. It verifies the signatures, writes `artifacts/podcasts/CutlinePods.ipa`, updates the app in place and launches it. Existing choices and the library survive an update with the same app identity.

```sh
podcasts/Scripts/Install.command
```

If macOS denies signing, check the login keychain in Keychain Access. Authorize development signing locally. Keep passwords out of chat and source files. The build log is `artifacts/podcasts/checks/install-build.log`.

### Optional listening tests

Standard Release and Debug builds include **PodcastMix.wav** and **PodcastSources.txt** when installed in the project. The research switch adds the generated voice example, the 236-clip comparison, paired labels and saved replays. To include these extra tests, first rebuild the fixtures described under [Listening check](#listening-check), [Comparison](Comparison.md) and [Tuned replay](Tuned.md#reproduce-the-checks). These require separately retained recordings and research outputs. The model archive does not contain them.

```sh
CUTLINE_INCLUDE_SAMPLES=YES podcasts/Scripts/Install.command
```

With the research files bundled, open **Settings → Advanced → Listening tests**. The paired and mix verification switches below also enable the research build. The regular player has the short mix under **Try the filter**. It also includes **Detector results & presets** and can compare part of your own episode.

## Verification

The first command runs offline Swift checks. The installer and archive tests can also run offline with `python3 -m pytest tests/test_public_models.py tests/test_archive.py` in a Python 3.11 environment with pytest. The remaining commands use live services, local recordings, model exports or a connected test device. The full phone check requires an installation with samples.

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

The default checks exercise feed parsing, URL validation, library persistence and filter preferences. The live checks query the Apple directory, public RSS feeds and Spotify metadata. Stream checks use FFmpeg, synthetic speech and an ephemeral loopback-only range server. They compare MP3 and M4A reads with local reference passages, including deep seeks. The playback check validates stereo channel balance, sample replacement, unchanged audio outside masks, scanner lookahead, cancellation, EOF, seeking, rejection of unsupported byte ranges and queue bounds. It exports the original-duration Bleep and Mute WAVs into `artifacts/podcasts/`. The long option tests continuous MP3 and M4A playback for nearly 17 minutes of source audio each. The human check needs the existing local NaturalVoices corpus and installed Apple English assets. No command trains a model.

The packaging script checks all exported WAV lengths and the contents of each labeled target and control before creating `artifacts/podcasts/Cutline-Listening-Mix.zip`. Run it after the playback check on a Mac with the Apple English assets.

The **--player** check runs the same full-episode worker across the ten original Nemotron and Apple Speech combinations on the Mac. It then changes settings in the middle of loopback stereo MP3 and M4A streams and checks unchanged samples, edit locations, byte ranges, memory and duration. Add **--long** for the full 19-minute real-speech fixture in each format. The **check-tuned.sh** check adds all three tuned settings, original-to-tuned switches and a comparison against the saved research scores. The **check-full.sh** device check runs all three tuned settings, the original model at 500 ms, the two-second presets and a combined stream, then drives an isolated silent player through changes, pause, seek, background policy and EOF. The background policy test invokes the handoff directly. It does not lock the phone.

The optional paired installer check opens the comparison and runs both detectors silently on the real mix. The earlier mix check measures the normal filter on the real and generated fixtures. Both retrieve only their own temporary timing report via Xcode. The Mac grades the predicted edits against local labels. Normal launches skip these checks.

On a booted simulator the public `--ui` suite checks settings, provider setup, invalid links and the interactive results guide. It uses a temporary library. With the optional recording, credits and compact models installed, the script also tests playback, live provider pages, switching back from the sample and keeping research controls off the main screen. These extra checks require a network connection. With the optional recordings and replays in place, run the following to include the additional playback and detector tests.

```sh
CUTLINE_INCLUDE_SAMPLES=YES CUTLINE_SIMULATOR="your-simulator-UUID" podcasts/Scripts/check.sh --ui
```

For the same setup in Xcode, set `CUTLINE_INCLUDE_SAMPLES = YES` in your ignored `Local.xcconfig` while testing. Clear the override before sharing any build. Check account sign-in and audible provider playback separately on a device.
