# Nemotron and Apple Speech on the same podcast audio

This page records the earlier two-engine study. For the current **TinyASR · 3 s** recommendation, see [podcast playback](../docs/PODCAST_PLAYBACK.md) and the [detector guide](Tuned.md).

**Nemotron reacted earlier on the simulated live stream.** That test measures how quickly a complete detector can act on arriving audio. For a prerecorded episode, the player can finish analyzing short windows before playback. The live results below do not rank the two podcast playback paths.

**Build 6** adds [Tuned 20 ms](Tuned.md) at 100, 250 and 500 ms in Mac replay. Tap it to compare with the original Nemotron, then tap Apple Speech to return to the pair described here. The results below refer to the original pair. For live tuned inference, use the full player.

## Hear the comparison

With the [optional listening tests](README.md#optional-listening-tests) installed, open **Settings → Advanced → Compare detectors**. The initial view is **Mac replay**, recorded at normal speed and played locally on the phone. Pick 100, 250, 500 ms or 3 seconds. Tap **Nemotron** and **Apple Speech** to switch at the current playhead. Use the replay arrow for repeated listens, or drag across the waveform. The green underline shows labeled speech. The orange overlay shows what the selected detector would remove. **Original** plays unfiltered audio. Any mode may contain explicit language.

Tap **Clip … of 236** and choose **Different** to find clips where the two methods disagree on full, partial or missed coverage, or whether to cut a clean clip. The **Test clips** menu also has a separate 51-second demo. **Run on iPhone** performs new analysis, with progress for both models. Running an isolated clip resets speech history. The full run preserves context across all 236 excerpts and requires keeping the app open. **Back to Mac replay** restores the saved comparison. The latest completed mix and full-track iPhone results stay on the phone.

For a full RSS episode, use the [main player](README.md#full-episode-controls) with **Bleep** or **Mute**. It runs the selected model over the episode and lets you change the detector or lookahead as you listen. It can process a prerecorded file faster than playback. Its source-time lookahead excludes computation time. Apple Speech uses bounded windows with final timestamps in the player. The lab below uses provisional alerts and counts computation against a simulated live deadline.

In the regular iPhone build, **Now Playing → More options → Advanced controls → Compare detectors** analyzes up to 30 seconds from the playhead with both models. It offers repeated listening with no accuracy score for unlabeled audio. YouTube and Spotify play through their own players.

## What the Apple score measures

On the eight-word iPhone mix, Apple raised eight correct alerts, all from provisional text. The first arrived 554 ms after onset and the median was 893 ms. At 500 ms, none could cover a whole word. Three could still cover part of a word. A solo Mac rerun had a median of 889 ms. Omitting time attributes gave 898 ms. Neither change brought an alert inside 500 ms.

The two detectors have different inputs to their decision rules. Nemotron can trigger on sound before it spells a word. Apple must emit a matching word. Replaying the saved Nemotron decoder tokens on the mix with only the spelling check also produced zero in-time alerts at 500 ms, even before counting compute time. The five timely Nemotron hits came from the acoustic path.

In a separate run of the episode player on the Mac at the same 500 ms of source lookahead, Apple fully covered 7/8 and Nemotron 5/8. At 2 s, Apple covered all 8 and left the clean controls untouched on that mix. That is the starting lookahead for Apple Speech in the episode player. Apple uses final word times, a broader list of word forms, padding and overlapping windows. This small demo is a troubleshooting check. It cannot establish a winner for other shows.

Use the [Apple transcript inspector](README.md#inspect-the-apple-transcript) in a fresh comparison to distinguish a provisional match from the final text. An audio timestamp describes where a word occurred. It does not say when the app received it.

## Mac results

Both engines processed the same 18,516,160 mono samples at 16 kHz, lasting 1,157.26 seconds. The local order in `Tests/Comparison.clips.json` contains 116 labeled words, 60 ordinary controls and 60 similar-sounding controls from 176 source recordings. Each excerpt has 100 ms of silence on either side. None of the demo source recordings were used. We selected this enriched test set before either timed run. It is useful for comparing engines, and does not estimate how often typical podcasts will trigger an edit.

**Ready** counts the first correct-class alert received by word onset plus the playback buffer, before the player's output reserve. **Full** counts words with no marked samples left. **First sound OK** also counts partial cuts if they cover the remainder after the estimated first phoneme. **Clean cut** is time removed within the 120 control clips, including spillover from adjacent clips. The columns are counts out of 116 except where indicated.

| Buffer | Detector | Ready | Full | Partial | Missed | First sound OK | Clean clips touched | Clean cut |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 ms | Nemotron | 0 | 1 | 51 | 64 | 1 | 9/120 | 2.02 s |
| 100 ms | Apple Speech | 0 | 0 | 3 | 113 | 0 | 17/120 | 4.64 s |
| 250 ms | Nemotron | 2 | 1 | 87 | 28 | 23 | 9/120 | 2.52 s |
| 250 ms | Apple Speech | 0 | 0 | 9 | 107 | 0 | 17/120 | 6.43 s |
| 500 ms | Nemotron | 83 | 80 | 24 | 12 | 84 | 9/120 | 3.28 s |
| 500 ms | Apple Speech | 6 | 5 | 38 | 73 | 17 | 17/120 | 8.01 s |
| 3 s | Nemotron | 110 | 108 | 3 | 5 | 108 | 36/120 | 41.14 s |
| 3 s | Apple Speech | 112 | 113 | 0 | 3 | 113 | 39/120 | 28.99 s |

An unrelated or wrong-class alert can accidentally cover a word. At 100 and 250 ms Nemotron's single full cover was incidental. If credit requires the matching alert itself to cover the entire word, the four counts are **0, 0, 79, 107** for Nemotron and **0, 0, 4, 112** for Apple. A correct alert can also arrive too late for the next output packet, and the fixed release can end too soon. At 250 ms, Nemotron had 41 alerts by the estimated first-sound deadline, yet only 23 edits covered the entire remainder.

Nemotron issued 116 alerts, of which 110 matched. Its median response from word onset was 389 ms and its 95th percentile was 806 ms. Apple issued 115 alerts, of which 113 matched. Its median was 919 ms and its 95th percentile was 1,329 ms. These response summaries include late matches within the scoring window. Apple made 112 of its 115 first alerts from provisional text.

**Paired differences.** At 500 ms, 78 words were ready only with Nemotron, one only with Apple, five with both and 32 with neither. The advantage was 66.4 percentage points, with a paired 95% bootstrap interval of 57.3 to 75.6 points. At 3 seconds, the counts were two only with Nemotron and four only with Apple. The difference was −1.7 points with an interval of −5.9 to +2.4. A two-word difference offers little evidence of a reliable winner. The bootstrap resamples target-bearing source recordings 5,000 times, keeping paired clips together. It describes sample uncertainty, excluding repeated-run and alignment variability.

### Trying shorter edits

At 3 seconds the baseline erased 313.96 seconds outside the labeled words for Nemotron and 312.26 seconds for Apple. These totals include unlabeled time within positive clips and the silent joins. The **Shorter edits** switch limits the reach to 1.5 seconds before the last submitted audio on both detectors. It leaves the 3-second decision deadline unchanged. This exploratory setting was added after seeing the long cuts.

| 3 s with shorter edits | Fully covered | Partial | Missed | Clean clips touched | Clean cut | Time removed outside targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nemotron | 107 | 3 | 6 | 20/120 | 10.34 s | 161.72 s |
| Apple Speech | 111 | 1 | 4 | 21/120 | 9.73 s | 159.62 s |

For prerecorded episodes, prefer the normal player’s timestamp-based edits for listening. Its separate [finalized Apple Speech check](README.md#listening-check) covered 110 words and touched 4.1 seconds of controls. That check analyzes complete overlapping windows and cannot be used to claim a 100, 250 or 500 ms reaction time.

## iPhone 17 Pro verification

Cutline Pods 0.3.0, build 3, was installed over the previous app. Both engines ran on the physical phone using the separate 50.97-second mix with 12 excerpts, eight targets and four controls. The phone ran iOS 27.2.1. I verified identical PCM digests and independently recomputed the phone’s total edited time for each setting. These are measured device results on a small demo. The 236-clip table above is the Mac run.

| Buffer | Nemotron full / partial / missed | Apple Speech full / partial / missed | First sound OK, Nemotron / Apple | Control time removed, Nemotron / Apple |
| --- | --- | --- | --- | --- |
| 100 ms | 0 / 0 / 8 | 0 / 0 / 8 | 0 / 0 | 0.30 s / 0 s |
| 250 ms | 0 / 5 / 3 | 0 / 0 / 8 | 1 / 0 | 0.44 s / 0 s |
| 500 ms | 5 / 2 / 1 | 0 / 3 / 5 | 5 / 1 | 0.70 s / 0 s |
| 3 s | 8 / 0 / 0 | 8 / 0 / 0 | 8 / 8 | 4.59 s / 1.04 s |

The iPhone’s eight matched alerts arrived a median 433 ms after onset for Nemotron and 893 ms for Apple. Nemotron emitted one additional alert and Apple emitted none. Nemotron’s nine alert labels and input positions matched MLX exactly. Apple’s input positions agreed with the Mac within 20 ms. Apple preparation took 167 ms and Metal preparation took 445 ms. The tests deliberately followed the input clock, so the measured 54.04 and 54.08 seconds include about three seconds of final silence. No inference throughput multiplier is inferred from a paced run. The largest feed lags were 4.72 and 2.55 ms respectively for Nemotron and Apple.

The [phone check script](Scripts/check-pair.sh) uses local research fixtures. The private outputs are `mix-report.json` and `mix-pairs.csv` under `artifacts/podcasts/paired/phone/`.

## Timing protocol

- A single causal pass per engine feeds all four buffers. The Mac replays ran concurrently on macOS 26.5.2 at low priority and 1× speed. The input PCM SHA-256 digest is `78c4d6735f49001e80ef5bbf584ad0ff0fabf599c9c454330376a960a76940a3`. Each engine receives three seconds of charged silence at the end, rounded up to its input cadence. Initialization is separate. Bluetooth, output device latency, network delivery and downloads are excluded.
- [Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b/tree/e550040c0478027ed679b2b6b0d055502c103663) uses the retained 4-bit encoder, layer 16 and 24 classifier, Staged gate and greedy text fallback. It receives 20 ms first and 80 ms thereafter. The Mac recorder uses MLX. The phone uses a native Metal encoder and RNN-T, Accelerate features and the same frozen classifier and thresholds. No fine-tuning was performed.
- Apple's [SpeechTranscriber](https://developer.apple.com/documentation/speech/speechtranscriber/reportingoption/volatileresults) receives contiguous 20 ms input and emits fast, revisable US English results. A provisional result can contain an entire phrase without individual times. We record the first appearance of a matching word, including one later revised away. Only new occurrences of each class in that phrase can fire. Neither finalized word boundaries nor transcript timestamps are used to backdate an edit.
- Both check the same six research spellings, with “fuck” and “fucking” sharing one class, and use a 720 ms per-class cooldown. For evaluation only, associate an alert once with the most recent unclaimed same-class word that had started and ended no more than 3 seconds earlier, or was still being spoken. The last submitted input position determines eligibility and the actual elapsed time determines timeliness.
- The renderer receives alerts alone. The earliest editable point is `ceil((ready_ms + 20 − buffer_ms) / 20) × 20`, clamped at zero. The end is 240 ms after the last submitted audio, clipped to the track. Overlaps are merged. The renderer charges a 20 ms output reserve. It never rewrites audio that already played. The iPhone renders the same decisions at normal speed without introducing another artificial wait during A/B listening.
- Word labels and [phone boundaries](../docs/DETECTION_FIRST_SOUND.md) are automatically estimated. There are isolated first-sound estimates for 114 words. The remaining two require full coverage. Only 34 satisfy the stricter agreement check with a second alignment. Coverage measures marked time, and human listeners may still understand the word. Real clips are a research sample with imperfect labels.
- Under concurrent load, the Mac’s Nemotron step time was 15.8 ms at the median and 82.0 ms at P99. Input lateness at P99 was 85.7 ms for Nemotron and 13.3 ms for Apple. The maximum was 505.5 ms and 128.9 ms respectively. The primary results charge observed delays. An optimistic sensitivity check replacing alert receipt by the submitted audio clock gives timely counts of 0, 4, 85, 110 and 0, 0, 7, 112. This removes both compute and queue delays after the input timestamp. It cannot separate scheduling from inference or remove delays internal to recognition.

## Checks and reproduction

[The Python scorer](Scripts/score-comparison.py) and [the Swift player](App/PairedComparison.swift) independently calculate scores and cuts. The Swift checks also exercise every clip across both engines and Original, Bleep and Mute. On the separate 51-second mix, the native Metal implementation on the Mac and MLX emitted the same nine alert classes on exactly the same 80 ms frames. Of 637 decoder frames, two differed in which frame contained a token. Concatenated tokens agreed. This establishes agreement on the demo only.

The simulator test opened both saved tracks, switched engines while audio was playing, exercised all four delays with all three listening modes at zero volume, opened the disagreement browser and checked the results screen. The [episode check](Tests/PairedEpisodeCheck.swift) also ran the native pair on the Mac against a byte-range MP3 served only on loopback. It decoded 480,000 mono samples starting at 40 seconds, produced six alerts per engine, and verified ungraded edits at all four settings. This checks the direct-enclosure path without sending a recording to an outside service.

The private inputs and run logs stay under `artifacts/podcasts/paired/`. The local `test-pairs.csv` pairs the two detectors on every input and buffer, with the optional 3-second variant flagged separately. The paired report `test-report.json` contains limits, per-word results, cut intervals and matched differences. The local `App/Resources/ComparisonTest.json` records the inputs, reference marks and both saved alert traces. The recognizers receive only PCM. The bench runs with the existing local MLX environment and Xcode 26 on Apple silicon.

```sh
# Run from the project root.
python3 podcasts/Scripts/prepare-comparison.py
podcasts/Scripts/paired-replay.sh --verify
podcasts/Scripts/paired-replay.sh --native
podcasts/Scripts/paired-replay.sh --episode
# These optional commands make a separate paced run or rebuild the phone weights.
podcasts/Scripts/paired-replay.sh --record
podcasts/Scripts/paired-replay.sh --pack
```

The new measurement is written under a dated folder. It leaves the published comparison intact. The signed app includes the [model notice](App/Resources/Notice.txt) and [license](App/Resources/NVIDIA-License.txt). Keep the recorded data and this build for private research.
