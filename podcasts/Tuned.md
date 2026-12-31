# Which detector should I use?

Choose **TinyASR · 3 s** with **Bleep** for prerecorded podcasts. This is the default on a fresh installation of the [recommended build](README.md#prepare-a-mac). For an existing installation, open **Settings → Advanced**, select **TinyASR**, choose **3 s** and set **Language filter** to **Bleep** or **Mute**. The setting persists across episodes. If TinyASR is missing, the build uses **Nemotron · 500 ms**. [Add the pack](README.md#add-tinyasr) when building the app.

**Why three seconds?** TinyASR reads overlapping sections of the recording on the CPU. It estimates the boundaries of each word, checks English spellings and applies a short margin. Three seconds lets the filter hear more of a phrase while leaving the rest of the sentence in place.

On the [19-minute Mac playback test](../docs/PODCAST_PLAYBACK.md), TinyASR covered **105 of 116** marked words with the first sound allowed and touched **4 of 120** clean clips. Nemotron at 500 ms covered 89 and touched 9. At 3 s Nemotron covered 108 but touched 37 clean clips. Try **Tuned 20 ms · 250 ms** for a shorter preview. Wait for queued audio to play, then tap **Back 15 seconds** to compare a passage.

[Developer setup](README.md#model-access) covers downloading TinyASR and both public Nemotron exports to a new checkout. The signed app includes the phone detectors. With the optional recording installed, open **Settings → Advanced → Real podcast mix** to [try the short sample](README.md#try-the-podcast-sample). Saved comparisons require the [optional research files](README.md#optional-listening-tests). During playback, open **More options → Advanced controls** for the timing controls.

## What “staged” means

**Nemotron** in the app is what the research notes call **staged Nemotron with text**. “Staged” describes two sound checks running during playback. “With text” adds a third chance to act using the same model’s transcript. All three were already present in build 5.

1. **Sound alone.** A strong pattern can trigger a cut immediately on the current check.
2. **More of the word.** Every 80 ms the detector also combines a score from 240 ms earlier with evidence from the current sound. A weak opening can become convincing. Strong detections never have to wait for this check.
3. **Recognized spelling.** As the same model produces text, the player looks for a target word in the pieces it has so far. This can catch words the sound checks missed. Duplicate alerts for the same word are suppressed.

For example, the first sound of “fun” and “fuck” is much the same. Committing to a mute on /f/ alone would cut plenty of ordinary speech. Half a second lets the recognizer hear more of the word before the corresponding audio reaches your ears. A late decision only helps if that audio is still editable. The player never sends this speech to a transcription service.

**Tuned 20 ms** uses the fine-tuned speech encoder and an early sound classifier. The newer training changed all 24 speech layers. This detector can act four times as often and can extend a cut while the word continues. It has no spelling fallback. The 100, 250 and 500 ms selections use the **same weights**, with separate decision rules. Neither version generates replacement speech. The player applies a mute or a bleep to the original audio.

**Apple Speech** looks for listed words in Apple's on-device English transcript. In the background either Metal detector hands off to Apple Speech when available. The next fallbacks are TinyASR and then the optional **MatchboxNet**. Without a background detector, filtered playback pauses. TinyASR stays active if already selected. Foreground playback restores your choice. Each detector remembers its own lookahead. Apple Speech and MatchboxNet start at 2 s, Nemotron at 500 ms and Tuned at 250 ms. Two or three seconds are available for all except Tuned. In **Compare detectors**, one shared delay applies to the whole comparison. It never changes episode preferences.

**Adaptive Earlybird** and **earlier tuned Nemotron** are comparison points from the research. The former uses a small model, different rules for each delay and a cut that can extend. The latter was fine-tuned for early detection but checked every 80 ms. Build 6 offers the original Nemotron and the 20 ms fine-tune in the full player.

## How to read the numbers

**Lookahead** limits how much later source audio can inform a cut. **Check interval** is how often a detector gets a chance to decide. **Edit grid** sets where cuts can start. **Queued** is filtered audio already waiting for playback. None is a measured time to start the player or change a setting. The episode player can scan faster than playback. A live microphone would have to wait for the incoming samples.

The [earlier comparison](../docs/PHONE_VALIDATION.md#catch-more-words-or-have-fewer-interruptions) measured two Nemotron options before TinyASR joined the player. Replaying the 938 marked words with the player’s timing and edit rules gave **755** timely catches for Nemotron and **702** for Tuned at 500 ms. In a separate 8.92 hours of conversation, their cuts outside marked words totaled **54** and **30**, respectively. The labels can miss words, so those counts are estimates of unnecessary interruptions.

Below the podcast recommendation, the **Detector results** screen shows the two Nemotron options under a stricter simulated deadline. Its table includes processing time and a 10 ms edit grid. To count as on time, the correct word class had to cover everything from the end of the first sound through the end of the word. Eight cases with no first boundary required whole-word coverage. An alert that starts too late, stops early or only overlaps the word does not qualify.

| Lookahead | Nemotron | Tuned 20 ms | Best on time | Earlier research leader |
| --- | ---: | ---: | ---: | --- |
| 100 ms | 10 | **156** | 16.6% | Adaptive Earlybird, 102 |
| 250 ms | 412 | **602** | 64.2% | Previous fine-tune, 597 |
| 500 ms | **741** | 700 | 79.0% | Original Nemotron, 741 |

- At **100 ms**, the improvement is real on this test, but 782 targets still failed the rule.
- At **250 ms**, the new option gained 190 over the original app detector and only five over the earlier experimental leader. It covered 82 more complete words than that earlier leader while removing 29 more seconds outside the marked words. The five-word advantage changed with processing times and alignment.
- At **500 ms**, original Nemotron covered 721 whole words against 681 and left 101 completely audible against 222. The tradeoff is that the new detector made fewer false alerts on the two isolated control sets.

The original had 26 alerts on 10.36 hours of ordinary speech and 13 on 1.88 hours of soundalikes. Tuned had 24 and 4 at 100 ms, 21 and 5 at 250 ms, and 20 and 5 at 500 ms. These are alerts before merging. On a separate continuous replay of 236 of the same excerpts, Tuned incurred one extra ordinary alert at 250 ms versus the earlier fine-tune. Only 100 ms improved on its previous leader while staying inside both alert limits in both tests. These are research results on familiar material. Your phone and new episodes can differ.

## What did the transcript contribute?

**The original benchmark already included spelling.** This follow-up isolates the transcript by removing its saved alerts while keeping all thresholds, the model, the 10 ms grid, measured processing times, the 20 ms safety margin and labels fixed. The result at 500 ms stays **741 to 700** for original versus tuned. All 741 on-time edits came from sound checks.

| Original Nemotron at 500 ms | Sound checks alone | Sound plus transcript |
| --- | ---: | ---: |
| Target words matched, including late alerts | 788 | 877 |
| Covered in time after the first sound | 741 | 741 |
| Whole word covered by the correct alert | 721 | 721 |
| Played fully intact after all edits | 146 | 101 |
| Time muted outside marked words on target clips | 276.42 s | 330.08 s |
| False alerts on ordinary speech / soundalikes | 25 / 13 | 26 / 13 |

“Matched” means a correct-class alert arrived between the word’s onset and a second after its end. An alert can therefore match too late to help. The extra 89 transcript matches became available a median of **832 ms** after the word began, including processing. The earliest arrived at 589 ms, the last at 1,550 ms. The earlier study’s 751 ms median covered all matches from text alone. It answered a different question.

At 500 ms, the matching transcript alerts muted part of 45 words and missed 44 entirely. Across target clips the text check masked a further 4.00 seconds after the first sounds while muting 53.66 extra seconds outside labeled words, which can include silence. One incidental overlap covered a whole word. Only the matching alert earns credit in the score. As a standalone detector, text scored 25 on-time words at 500 ms, all already covered by the original sound checks. Only two of those 25 were outside the fine-tune’s 700. That overlap is descriptive. Running both models together would also require measuring compute and false alerts.

**Listen at 46.47 s in the real podcast mix.** The marked word ends at 46.95 s. Nemotron finishes recognizing it in text at 47.22 s. With half a second of lookahead, the full player starts the cut at 46.72 s. You hear 250 ms and lose the last 230 ms. The phone recorded that exact interval. [Adjust the illustration](../docs/LOCAL_DEMOS.md#dashboard) to see how the same recognition time changes the cut.

### Which check triggered each timely edit?

An offline verification replayed all 791 excerpts in which the original issued an acoustic alert, stopping each recording at the last such alert. All 30,512 decision steps reproduced the stored sequences of acoustic, transcript and combined alerts up to those points. The table uses the original processing times to score those decisions. “Direct” means the current sound score cleared the threshold on the alerting check, even if the second check also agreed. That check can occur well into a word. “Recheck” means the current score alone fell short and combining it with the evidence from 240 ms earlier cleared the threshold.

| Lookahead | Direct sound | Needed recheck | Added by spelling | Total on time |
| --- | ---: | ---: | ---: | ---: |
| 100 ms | 10 | 0 | 0 | 10 |
| 250 ms | 411 | 1 | 0 | 412 |
| 500 ms | 726 | 15 | 0 | 741 |

In the full player’s real mix, listen at 15.19 s for a direct check. The sound alert arrives at 15.62 s, ahead of the text at 16.02 s. At 35.95 s, the detector flags the word at 36.50 s using the recheck. The transcript also agrees at that moment. At 46.47 s the sound checks miss, leaving only the transcript. These three examples use the native code’s saved scores. The 500 ms edits agree with the iPhone’s output.

### When more lookahead is available

This exploratory replay asks which of the same 89 extra matches can now meet the deadline. The original comparison used the first three rows. Longer settings illustrate how late text affects a prerecorded podcast. Only some settings appear in the app. Increasing the lookahead also lengthens cuts, so these scores alone do not establish the best listening experience.

| Lookahead | Sound alone | With transcript | Extra on time | Extra partial | Extra too late |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 10 | 10 | 0 | 0 | 89 |
| 250 ms | 412 | 412 | 0 | 1 | 88 |
| 500 ms | 741 | 741 | 0 | 45 | 44 |
| 750 ms | 773 | 812 | 39 | 39 | 11 |
| 1 s | 773 | 853 | 80 | 8 | 1 |
| 1.5 s | 773 | 862 | 89 | 0 | 0 |

## Three ways to test

- **Detector results & presets** shows these research scores offline. It applies the preferred full-player choice for each lookahead. The private [dashboard](../docs/LOCAL_DEMOS.md#dashboard) uses the same exported data.
- **Compare detectors** replays saved Mac edits for 236 continuous excerpts or a separate 51-second real podcast mix. Select Tuned to compare it with the original. The lab keeps its original 20 ms edit grid across the three engines. Its 116 marked words are a subset of the larger study. **Run on iPhone** and the short custom clip test compare the original and Apple Speech.
- **Now playing** runs the selected detector locally over full episodes. The original 4-bit model keeps its existing player edit policy. The fine-tune uses a 10 ms edit grid, 20 ms safety margin and adaptive extension. A saved score is never used to decide a live edit. Neither the 938-word study nor the saved lab scores are accuracy measurements from your iPhone.

## Does the native code agree with the experiment?

On the Mac, the same Swift and Metal detector used in the iOS player made all 219 expected alerts across the three settings during the 19-minute replay. It reported 216 at exactly the same sample time. Two alerts at 250 ms and one at 500 ms were one check later. The reference used MLX. The two implementations differ slightly in floating-point scores.

| Lookahead | Alerts with the same class | Same timestamp | On time with the original processing trace, MLX / native | On time with audio prebuffered, MLX / native |
| --- | ---: | ---: | ---: | ---: |
| 100 ms | 58/58 | 58 | 14 / 14 | 18 / 18 |
| 250 ms | 80/80 | 78 | 57 / 57 | 60 / 59 |
| 500 ms | 81/81 | 80 | 73 / 73 | 73 / 73 |

These are counts out of 116 targets on a continuous replay with 10 ms edits. The prebuffered columns assume the model finished processing before playback. The three timing shifts changed no alert counts on the ordinary or soundalike clips. With the original processing trace at 250 ms, the native run exposed 40 ms more speech past the initial sound. On the separate short mix the original detector's tokens, scores, alerts and sampled hidden values were identical to build 5 over 637 checks.

## On the iPhone 17 Pro

[Build 7](README.md#build-7-on-iphone-17-pro) changes the starting detector and lookahead. In a repeat of the four passes below, **every cut started and ended at the same time as in build 6**. The new default reached 10.2× real time. The player also completed a seven-pass check with live setting changes. Keep the app in the foreground for this diagnostic. Switching away interrupted the first attempt when iOS suspended GPU work.

Cutline Pods 0.5.0 build 6 was installed over build 5. The first four silent foreground passes each checked all 815,520 frames on both channels of the bundled 50.97-second real speech mix. The three tuned passes produced the exact same replacement intervals as the independent playback editor. The original 500 ms intervals also matched the native alert trace. A separate follow-up switching test was interrupted when iOS stopped background GPU commands. No incomplete stream is used in the table.

| Full episode mode | Elapsed | Throughput | Full / partial / untouched | Unmatched cuts | Total muted |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nemotron, 500 ms | 5.53 s | 9.2× | 5 / 2 / 1 | 2 | 6.66 s |
| Tuned, 500 ms | 14.01 s | 3.6× | 4 / 0 / 4 | 0 | 3.00 s |
| Tuned, 250 ms | 13.84 s | 3.7× | 3 / 1 / 4 | 0 | 2.02 s |
| Tuned, 100 ms | 14.23 s | 3.6× | 0 / 4 / 4 | 0 | 1.48 s |

The [phone readout](../docs/LOCAL_DEMOS.md#dashboard) measures audio processed per second, including startup and checking. It counts actual overlap with eight marked words, regardless of predicted class. This is a smoke test on a local recording. Network buffering, background handoff, battery drain, sustained performance and accuracy on new shows are separate questions. The first tuned pass was at 100 ms. Later tuned passes could reuse the validated weights.

## Reproduce the checks

Run from the project root with the existing local corpus, checkpoints and environments. Keep the two exported binaries in `artifacts/podcasts/paired/`. The tuned export adds about 1.18 GB of FP16 weights. The app verifies their digest before use. It runs one Metal encoder at a time and can reuse verified, read-only file mappings from the signed bundle.

```sh
# Only needed to rebuild missing exports
podcasts/Scripts/paired-replay.sh --pack
PYTHONPATH=.:.phonemeenv:src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  ../lfm-audio-inference-lab/.venv/bin/python -Bu podcasts/Scripts/pack-cadence.py

# Validate generated pages, saved comparisons and the live audio path
.trainenv/bin/python podcasts/Scripts/export-detector-guide.py --check
.trainenv/bin/python podcasts/Scripts/export-tuned-replay.py --check
.trainenv/bin/python podcasts/Scripts/export-player-mix.py --check
PYTHONPATH=.:.phonemeenv:src .trainenv/bin/python -B podcasts/Tests/trace-stages.py
.trainenv/bin/python podcasts/Scripts/export-spelling.py --check
# Optional. Replay the original acoustic alerts to identify which check fired.
PYTHONPATH=.:.phonemeenv:src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  ../lfm-audio-inference-lab/.venv/bin/python -Bu podcasts/Tests/trace-stages.py --capture
PYTHONPATH=.:.phonemeenv:src .trainenv/bin/python -B podcasts/Tests/trace-stages.py --routes
podcasts/Scripts/check-tuned.sh
# Include the entire 19-minute continuous test for Metal vs MLX
podcasts/Scripts/check-tuned.sh --long

# With the signed build installed and the paired phone unlocked
podcasts/Scripts/check-full.sh "$CUTLINE_DEVICE_ID"
PYTHONPATH=.:.phonemeenv:src .trainenv/bin/python podcasts/Tests/check-tuned-player.py \
  --device artifacts/podcasts/checks/latest-player.json
# Compare just the four completed measurements behind the device table
PYTHONPATH=.:.phonemeenv:src .trainenv/bin/python podcasts/Tests/check-tuned-player.py \
  --device artifacts/podcasts/checks/first-build6.json
```

The native implementation batches four staggered 20 ms histories for the first eight layers on Metal. The deeper context comes from the earliest tick of the packet. The classifier advances one tick at a time. A prefix test changes only future samples and checks that earlier outputs are identical. The player test compares every replacement interval against an independent Python editor. The phone check uses a disposable library and silent playback.

[Experiment and uncertainty](../docs/CADENCE20.md) · [Saved lab protocol](Comparison.md) · [Research history](../docs/CUTLINE_STORY.md) · [Private listening examples](../docs/LOCAL_DEMOS.md#cadence)
