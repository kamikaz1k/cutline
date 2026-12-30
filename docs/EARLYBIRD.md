# Stock Earlybird vs Nemotron on podcast speech

The later [local fine-tuning study](EARLYBIRD_LOCAL.md) keeps these stock measurements as a separate baseline. It covers 10,610 clips with the new detector and the same Nemotron reference.

[Protocol and reproduction](EARLYBIRD_PROTOCOL.md) · [Original listening test](../podcasts/Comparison.md) · [Private progress monitor](LOCAL_DEMOS.md#dashboard)

## Additional check on 3,240 isolated clips

**At 250 ms the first-sound scores were essentially tied.** Earlybird fully hid more words at that delay. Nemotron protected more words at 500 ms and had fewer false alerts. The first 3,240 clips in the larger benchmark contain 385 timed words from 31 target-bearing recordings. I paused this optional run after 108 saved batches to keep the test time down. This is a verified subset. Its composition can differ from the full 938-word set. The two studies overlap and their results should not be added.

| Delay | Earlybird strict | Nemotron strict | Earlybird first allowed | Nemotron first allowed |
| --- | ---: | ---: | ---: | ---: |
| 100 ms | 3 | 0 | 32 (8.3%) | 4 (1.0%) |
| 250 ms | 67 | 6 | 176 (45.7%) | 175 (45.5%) |
| 500 ms | 271 | 311 | 286 (74.3%) | 320 (83.1%) |

On 3.08 hours of ordinary controls, Earlybird issued 17 alerts (5.5 per hour) and Nemotron issued 9 (2.9 per hour). Over 0.56 hours of similar-sounding speech the counts were 4 and 3. Earlybird matched 339 targets with a 305 ms median from onset. Nemotron matched 367 with a 350 ms median. The separate spelling-only Nemotron trace, which bypasses the existing trained detector, passed on 0, 0 and 10 words with the first sound allowed.

At 250 ms, 105 words passed with both, 71 with Earlybird alone and 70 with Nemotron alone. The paired 95% interval for the first-sound advantage was −6.4 to +8.3 percentage points. At 500 ms the gap was −8.8 points (−15.7 to −1.2). These clips reset between recordings. The isolated onset grid and the processing time distribution differ from the continuous replay.

[Snapshot report](../artifacts/detection/replay/earlybird/podcasts/prefix-3240/report.json) · [Paired words](../artifacts/detection/replay/earlybird/podcasts/prefix-3240/pairs.csv) · [Snapshot scorer](../detection/earlybird_snapshot.py)

## Continuous replay from the app

**Earlybird caught more words at 250 ms. Nemotron protected more at 500 ms.** Neither reliably handled 100 ms. At 250 ms the Earlybird cuts left some long passages of target speech audible. Its higher pass count at this setting should be considered alongside the amount that remained audible.

The 19-minute stream contains 116 marked words and 120 clean or similar-sounding controls. Both detectors saw the same 18,516,160 samples at normal speed, including the same joins. The comparison uses an unmodified [Earlybird-29M release](https://huggingface.co/sahilmahendrakar/Earlybird-29M/tree/b24d6bd6b92ab2a0ef31e438b775662d495c0860) alongside the saved 4-bit Nemotron Staged + text detector with its existing trained head. No new training was done. These are Mac replays with separate timing measurements. The phone app was unchanged.

Only the **first matched alert** for each occurrence earns coverage credit. **Strict** requires hiding the entire marked word. **First allowed** also counts edits that let at most the opening phoneme through and cover everything thereafter. Two words without a usable first-sound boundary must be completely covered. The last two columns measure what would actually play after all cuts, including incidental coverage.

| Delay | Detector | Strict / 116 | First allowed / 116 | Target speech left of 39.06 s | Control audio removed |
| --- | --- | ---: | ---: | ---: | ---: |
| 100 ms | Earlybird | 0 | 3 (2.6%) | 33.26 s | 1.44 s |
| | Nemotron | 0 | 0 (0%) | 33.00 s | 2.02 s |
| 250 ms | Earlybird | 10 | 33 (28.4%) | 24.45 s | 2.08 s |
| | Nemotron | 0 | 22 (19.0%) | 22.16 s | 2.52 s |
| 500 ms | Earlybird | 60 | 70 (60.3%) | 14.12 s | 3.04 s |
| | Nemotron | 79 | 83 (71.6%) | 6.78 s | 3.28 s |

At 250 ms, **14** words passed with both models, **19** only with Earlybird and **8** only with Nemotron. Neither passed on 75. The gain was 9.5 percentage points, with a paired 95% bootstrap interval of +0.9 to +18.3 points. At 500 ms, 56 passed with both, 14 only with Earlybird and 27 only with Nemotron. The gap became −11.2 points (−21.9 to −0.9). These intervals resample 78 target-bearing recordings. They omit alignment error and variation in computer load.

At 250 ms each engine touched 9 of the 120 control clips. Earlybird touched two ordinary and seven similar-sounding controls. Nemotron touched six ordinary and three similar-sounding controls. A neighboring cut can spill across a join. The extra validation subset supplies the longer control sample for false-alert rates.

### Listen to all the disagreements

Each six-second pair plays **Earlybird first and Nemotron three seconds later**. The marked word starts 1.2 seconds into each side. The tracks include every word on which the matching first-sound scores differed. Both use the actual merged playback cuts. The samples are selected for listening and do not represent ordinary podcast listening. Explicit speech remains.

| Listen locally | Duration | Only Earlybird passed | Only Nemotron passed |
| --- | ---: | ---: | ---: |
| [100 ms](../artifacts/podcasts/earlybird/listen/100ms.wav) | 0:18 | 3 | 0 |
| [250 ms](../artifacts/podcasts/earlybird/listen/250ms.wav) | 2:42 | 19 | 8 |
| [500 ms](../artifacts/podcasts/earlybird/listen/500ms.wav) | 4:06 | 14 | 27 |

The [time index](../artifacts/podcasts/earlybird/listen/index.csv) lists the source, target word, estimated opening duration, alignment agreement and each outcome. The [credits](../artifacts/podcasts/earlybird/listen/Source.txt) document the speech sources and modifications. I checked all 792,320 target samples against the recorded decisions.

### Why the published app score is one higher

The [original player](../podcasts/Scripts/score-comparison.py) gives credit when any combination of cuts happens to cover a label. Under that convention Nemotron fully covers 1, 1 and 80 words, and passes the first-sound rule on 1, 23 and 84. One word was covered incidentally at each setting. Both sets of Earlybird counts are identical under the two conventions. The [Swift player check](../podcasts/Scripts/check-earlybird-player.py) reproduced the merged cuts and scores and exercised all 236 excerpts in original, muted and bleeped modes.

### Recognition time and rendering time

Earlybird matched 104 words from 110 alerts. Nemotron matched 110 from 116. Each model issued six unmatched alerts. Each correct-class alert may be early enough for the deadline but still miss a block boundary or expose the ending. At 250 ms Earlybird had 39 correct alerts by the first-sound deadline, 34 that could still reach it after output scheduling, and 33 that covered the ending too. Nemotron had 41, 24 and 22 respectively.

| Measured on Mac | Earlybird, CPU | Nemotron, MLX |
| --- | ---: | ---: |
| Median onset to decision, all matches | 409 ms | 388.5 ms |
| 95th percentile onset to decision, all matches | 2,511 ms | 806 ms |
| Median computation per 80 ms update | 29.1 ms | 15.8 ms |
| 99th percentile computation per update | 299.2 ms | 82.0 ms |
| 99th percentile input scheduling delay | 3,422.8 ms | 85.7 ms |

On the **102 words both matched**, Earlybird needed less audio for 71, tied on 15 and needed more for 16. Its paired median advantage was one 80 ms update. After computation and queueing it was faster on 54, with a paired median advantage of 7.5 ms. Those differences compare the same word in both engines before taking the median. They cannot be recovered by subtracting the two all-match medians.

The Earlybird process ran one low-priority CPU thread. It took more than one 80 ms update period on 2,035 of 14,504 steps. Peak input lag reached 5.26 seconds. The model's 16.8 MB packed checkpoint expands to floating-point weights for this implementation. The runtimes, computer load and numeric formats differ. The table measures the observed implementations and cannot predict phone performance.

**Equal-cost timing check.** Holding the emitted spellings fixed, replace all scheduling and inference time with one common cost per update. Both scenarios retain the 20 ms output reserve, block rounding and 240 ms forward mute. They are hypothetical, and the actual results above include the stalls.

| Detector | Cost per update | 100 ms, first allowed | 250 ms | 500 ms |
| --- | ---: | ---: | ---: | ---: |
| Earlybird | 20 ms | 10 | 56 | 88 |
| Nemotron | 20 ms | 0 | 27 | 84 |
| Earlybird | 0 ms | 14 | 61 | 89 |
| Nemotron | 0 ms | 0 | 39 | 86 |

Even with zero computation, stock Earlybird covers only 61 of 116 words at 250 ms with this policy. Faster inference could recover part of the gap. More accurate early recognition and better editing would still be needed.

### Sensitivity to the first sound and confidence

Moving each estimated first transition 40 ms earlier or later changes the 250 ms count to 26–42 for Earlybird and 10–42 for Nemotron. Of 34 targets on which the two automatic alignments agreed, 11 vs 6 passed at 250 ms and 25 vs 25 at 500 ms. These are timing estimates. A listener can sometimes infer the word from context alone.

At 250 ms the two F-word forms accounted for 14 of Earlybird's passes and 12 of Nemotron's, out of 45 such targets. The Earlybird advantage also appeared on other sounds. Requiring a minimum confidence of 0.50 reduced Earlybird's overall 250 ms passes from 33 to 19 and control time removed from 2.08 s to 1.52 s. At 0.90 the corresponding values were four and 1.24 s. Neither threshold was selected on the test.

[Per-word pairs](../artifacts/podcasts/earlybird/test-earlybird.pairs.csv) · [Full report](../artifacts/podcasts/earlybird/test-earlybird.report.json) · [Recorded decisions](../artifacts/podcasts/earlybird/test-earlybird.json) · [Original Nemotron trace](../artifacts/podcasts/paired/test-nemotron.json)

## Do next-word guesses help?

**Keep the word-in-progress signal and leave next-word guesses off for now.** In a second pass, Earlybird generated up to two guesses per update. All 14,504 in-progress target observations matched the first pass, including confidence, position, and empty updates. For an honest comparison of guess policies the following rows use this second pass's identical timing, including the cost of generating guesses, even for the row that ignores them.

| Alert rule on the second pass | 100 ms | 250 ms | 500 ms | Unmatched alerts | Control time cut at 250 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| In-progress words alone | 1 | 26 | 44 | 6 | 1.02 s |
| Also accept guesses at 50% confidence | 1 | 26 | 44 | 6 | 1.02 s |
| Also accept every guess | 3 | 25 | 41 | 14 | 1.46 s |

Counts include the first phoneme allowance, out of the same 116 words. **No exact spelling arrived before onset.** Among 46 target-form guesses, three updates anticipated two same-class targets within the next second of input. Only one was ready before the word started. It was the other F-word form, 44 ms early at about 0.5% confidence. Only two target guesses had confidence at or above 50%, neither before onset. Pre-onset predictions earn no credit as detections.

The second run's median update took 46.9 ms, with maximum input lag of 32.87 s. Machine load also varied between passes. The difference between 33 passes on the original run and 26 with the same words on this pass cannot be attributed solely to enabling guesses. Holding processing time at a hypothetical 20 ms per update, the 250 ms counts were 56 for the spoken hypothesis, 57 for also accepting confident guesses, and 56 with all guesses.

[Prediction report](../artifacts/podcasts/earlybird/test-guesses.report.json) · [Paired observations](../artifacts/podcasts/earlybird/test-guesses.pairs.csv)
