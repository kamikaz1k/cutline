# At 250 ms the verifier covered more words on time in isolated clips

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

28 December 2026 · [Phone player](LOCAL_DEMOS.md#recovery) · [Dashboard](LOCAL_DEMOS.md#dashboard) · [Measurements](EARLYBIRD_RECOVERY_TABLES.md) · [Repeat the experiment](EARLYBIRD_RECOVERY_REPLAY.md)

**Compare the 250 ms Earlybird verifier with Adaptive in the next listening test. Keep staged Nemotron for 500 ms and prerecorded material.** The verifier's timing advantage did not repeat in the [continuous check](#what-happens-without-resets). At 100 ms, even the strongest first-sound result from the main comparison covered only 110 of 938 words. The more conservative verifier avoids extra false alerts there, but most of its gains are late partial cuts.

At 250 ms the verifier covered **35 more words on time**, fully muted **70 more words**, and cut 1.24 fewer seconds of control audio than adaptive Earlybird. It rescued 32 untouched words while losing 32 others. The original question was whether the extra classifier could prevent more words from escaping completely without adding false alerts. **The main verifier did not achieve both goals at any of the three delays.** Some of the preselected alternatives did better on that narrower objective.

## Same words and playback rules

We replayed the same 10,610 clips with 938 timed target occurrences. An on-time hit needs the right class and an edit covering the end of the first sound through the end of the word. For eight unaligned words the stricter full-word rule applies. A fully audible miss received no edit anywhere in the word. Even a tiny overlap removes a word from that miss count. The remaining words include partial cuts. A different failure is a missed **detection**, where no correct-class alert ever matched.

The control columns count alerts on 10.36 h of randomly sampled ordinary speech and 1.88 h of additional similar-sounding controls. The ordinary group can itself contain near misses. Both counts must stay level or fall for a comparison to pass. Limits are observed counts on this benchmark. They do not guarantee the same rates on new shows.

| Delay | System | On time ↑ | Full mute ↑ | Fully audible ↓ | No matched alert ↓ | Ordinary / similar ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 100 ms | Adaptive Earlybird | 94 | 1 | 500 | 375 | 26 / 9 |
| | **With verifier** | **110** | 1 | **383** | 314 | 28 / 13 |
| | Staged Nemotron | 7 | 1 | 387 | 61 | 26 / 13 |
| 250 ms | Adaptive Earlybird | 551 | 89 | 299 | 282 | 34 / 16 |
| | **With verifier** | **586** | **159** | 299 | 301 | 33 / 14 |
| | Staged Nemotron | 387 | 10 | **181** | 61 | 26 / 13 |
| 500 ms | Adaptive Earlybird | 658 | 648 | 268 | 268 | 33 / 14 |
| | **With verifier** | **661** | 653 | 269 | 272 | 32 / 14 |
| | Staged Nemotron | 739 | 721 | **101** | 61 | 26 / 13 |

The 100, 250 and 500 ms numbers are **added playback delay**. The detectors only see the prefix delivered so far. They update every 80 ms. Each edit respects the measured processing queue, a 20 ms guard and a 20 ms playback grid. The first stage reproduced every stored adaptive alert sequence at all three delays. A separate scorer verified the decisions against the original playback calculations. Giving every detector the same 8 ms service time leaves the 250 ms count at 551 and 586 for Earlybird and its verifier, while Nemotron rises to 433.

## Where the misses went

| Delay | Previously untouched, now muted at least partly | Of those, covered on time | Newly untouched | Net fewer untouched | Change in on-time hits | No extra control alerts vs adaptive |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 100 ms | 145 | 19 | 28 | +117 | +16 | No |
| 250 ms | 32 | 22 | 32 | 0 | +35 | Yes |
| 500 ms | 46 | 45 | 47 | −1 | +3 | Yes |

The 250 ms gain includes **56 newly on-time words and 21 lost on-time words**. There were 25 new correct-class detections and 44 lost, so the total number of matched alerts fell by 19. The verifier does a better job on timing while missing some words altogether. The number of unmatched alerts in timed positive clips stayed at 16. Time removed outside marked targets on those clips fell from 131.32 to 119.18 seconds. Speech still audible past the allowed first sound fell from 74.00 to 69.35 seconds.

The two F-word forms account for 21 fewer untouched words at 250 ms. Another 20 instances of “shit” escaped entirely. The same class lost 47 on-time hits at 500 ms. That class accounted for most similar-sounding development false alerts, and the selected rule penalized it. The counts describe a tradeoff. They do not isolate the penalty from all the other changes.

The 938 words come from only 34 linked groups, including three that account for 573 words. The paired 95% group interval for the 250 ms on-time gain is **+1.49 to +6.04 percentage points**. The interval for fewer fully audible misses is −1.75 to +1.80 points. Leaving out any one group preserves a gain of 24–37 on-time hits. The ordinary false-rate difference spans −1.15 to +1.10 alerts per hour. This rules out a claim of proven false-alert equivalence. See [source sensitivity](EARLYBIRD_RECOVERY_AUDIT.md).

## Which settings recovered words with no extra control alerts?

Each row below compares with **adaptive Earlybird at that delay**. We fixed the configurations using development audio, then examined their tradeoffs on test. These examples are exploratory. Picking a different winner at each delay using this table would need confirmation on fresh shows.

| Delay | Setting | Rescued − lost | Net fewer fully audible | Change in correct detections | Change in on-time hits | Ordinary / similar | Change in unmatched alerts on positive clips |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 ms | Conservative verifier | 122 − 46 | +76 | +27 | −19 | 21 / 8 | 0 |
| 250 ms | Extra route | 2 − 0 | +2 | +2 | +1 | 34 / 16 | 0 |
| 250 ms | Direct head, adaptive limits | 21 − 15 | +6 | −10 | +38 | 31 / 15 | +2 |
| 250 ms | Wait 80 ms, adaptive limits | 41 − 26 | +15 | −2 | −37 | 31 / 12 | −2 |
| 500 ms | Extra route | 1 − 0 | +1 | +1 | +1 | 33 / 14 | 0 |
| 500 ms | Verifier, adaptive limits | 32 − 23 | +9 | +6 | +12 | 28 / 13 | +3 |
| 500 ms | Direct head, adaptive limits | 39 − 20 | +19 | +16 | +23 | 32 / 14 | +4 |

If we also require **no increase in unmatched alerts in positive clips**, the extra route at 250 and 500 ms is the clearest small gain. It retains the original decision when it fires and lets the verifier add an alert. In these runs it left every previously edited word at least partly muted. An unmatched alert is a warning about a possible unnecessary edit. A duplicate or a missing annotation can also cause one. The original two control groups remain the predefined test for false alerts.

- **100 ms.** Of the conservative verifier's 122 recoveries, only nine passed the first-sound requirement and 38 muted at least half the word. The new rule saved 21.37 seconds past the first sound overall. It cannot reliably hide profanity at this delay.
- **250 ms.** The extra route was the safest additive option on these data. The direct head used the same network capacity as the verifier but read only speech features. The final score still included the original detector. It gained 38 on-time hits, with two extra unmatched alerts in positive clips. This control makes it premature to credit the gain to the first classifier's score history alone.
- **500 ms.** Even the direct head's 249 untouched words are well above Nemotron's 101, and its 32 ordinary alerts exceed Nemotron's 26. The main classifier failed at least one of Nemotron's two control limits at every delay. Across systems, alert counts and seconds of removed audio are separate questions.

## A more promising teacher

In our original Nemotron experiment we **froze the speech encoder** and trained a small head. For this study I trained seven new heads on Modal to see what the saved layers expose. With the same 8 ms allowance at 250 ms, layer 16 alone covered 605 words, layer 24 alone covered 130, and both together covered 604. They produced 38 / 11, 32 / 6 and 33 / 15 false alerts, respectively. A high-capacity speech recognizer can identify a word eventually while exposing useful early evidence much more strongly in a middle layer.

Charging the two-layer head the previously measured full-precision Nemotron runtime plus 1 ms per update gives **565 on-time, 222 untouched and 33 / 15 false alerts** at 250 ms. Compared with adaptive Earlybird, 146 previously untouched words acquired an edit and 69 newly escaped. Of those 146, 98 were covered on time and one overlap was incidental. The estimated net improvement of 77 has a linked-group interval of +2.67 to +13.50 points. The smaller on-time change of +14 has an interval spanning zero. Extra unmatched alerts in positive clips rose by two. This is an exploratory simulation on stored activations. It uses the large encoder, which is more expensive than the small verifier.

See the [research review](EARLYBIRD_FEATURES.md) and [cost scenarios](EARLYBIRD_FEATURE_COSTS.md) for the evidence and limitations. For a follow-up, compare the direct head against an equally sized student trained to predict layer 16 and 24 evidence from the same prefix. Include real clean continuations of difficult sounds, use a 20 ms auxiliary clock, and keep a simple supervised baseline. Freeze the operating points before evaluating new shows.

## What happens without resets

We joined 116 clips with one target each, 60 ordinary clips and 60 soundalike clips into a 19.29-minute stream. These are **the same words and boundaries** in both columns of the [matched replay](EARLYBIRD_RECOVERY_TABLES.md#uninterrupted-replay). Each cell gives on-time hits / fully audible words / full mutes out of 116. This is a subset of the original benchmark. The uninterrupted run changes the available history, clock alignment and processing times together.

| System at 250 ms | Separate clips | Continuous | Clean audio muted in stream |
| --- | ---: | ---: | ---: |
| Adaptive Earlybird | 62 / 42 / 12 | 59 / 44 / 11 | 1.28 s |
| Main verifier | 63 / 43 / 17 | 58 / 43 / 18 | 0.54 s |
| Staged Nemotron | 39 / 34 / 0 | 22 / 28 / 0 | 2.52 s |
| Direct head | 65 / 38 / 15 | 59 / 42 / 13 | 1.20 s |
| Wait 80 ms | 54 / 42 / 3 | 46 / 45 / 3 | 0.62 s |
| Nemotron 16 + 24 | 53 / 45 / 13 | 51 / 44 / 14 | 0.85 s |

The verifier's advantage was only one on-time word on this subset in isolation. In the stream it trailed by one, but fully muted seven more and removed 0.74 s less clean speech. At 500 ms staged Nemotron covered 83 and left 12 untouched, compared with the verifier's 75 and 39. [All delays and methods](EARLYBIRD_RECOVERY_TABLES.md#uninterrupted-replay) use the same source audio. Clean time can change with the number and length of interruptions.

The experimental two-layer detector ran a full-precision streaming Nemotron encoder without the transcript decoder, with all three decision rules active. Across 14,504 updates the median computation was 20.64 ms and the 99th percentile was 133.92 ms. **352 updates** took more than the 80 ms between inputs. Replaying these times in order made **922 updates** take over 80 ms from input to completion, including 492 over 250 ms. The worst delay was 2.57 s. Those counts include updates with no target word. Optional pauses between measurements are excluded.

At 250 ms the exact same two-layer alerts covered 51 words using this queue, 56 if each update could start immediately and 58 with 8 ms processing throughout. The latter two are timing simulations. The queued result left 44 words fully audible, the same as Adaptive. This smaller check did not reproduce the large recovery estimated across all 938 words. Before changing the default, repeat on new episodes with an uninterrupted playback clock and record delays on the target device.

## What ran where

The [training protocol](EARLYBIRD_RECOVERY_PROTOCOL.md) used three excluded-fold classifiers, five verifier variants and seven separate feature probes. The Mac sent numerical features and labels from 30,768 training clips to one Modal worker at a time. No development or test data, transcripts or raw recordings were sent. We chose settings on 9,196 development clips and reused a known benchmark with automatic word and phoneme boundaries. Six English spellings map to five classes.

The A10 processed the first 1,000 matched batches in 3.81 seconds, compared with 88.60 seconds on the Mac. That is **23.2×** over those batches or **19.4×** using the longer Mac average. The original transfer took 6 minutes 16 seconds. Reported combined cost was **$0.16**. The [timing breakdown](EARLYBIRD_MODAL.md) separates training, transfer and inference. The temporary profile and cloud staging have been removed. The inputs and results remain on the Mac.

The small verifier adds about 2.63 MB to the existing 21.66 MB of Earlybird weights. The extra decision step, including the gate and any spectral features, took a median 0.11–0.17 ms on cached inputs. The full small system took a median 3.0–3.9 ms per 80 ms update on the short mix. The Mac and Tailscale results do not measure native iPhone inference. The [player](LOCAL_DEMOS.md#recovery) uses rendered audio. Try clip 6 at 250 ms, then clip 4 at 500 ms. Use **Test method** to change the fourth button and **Adaptive** to hear what changed.
