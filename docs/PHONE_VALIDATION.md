# Which model should I use in Cutline Pods?

Earlier validation, 29 December 2026 · [Private dashboard](LOCAL_DEMOS.md#dashboard) · [Listen blind](LOCAL_DEMOS.md#blind-listening) · [Plan and limits](EARLYBIRD_DISTILL_PROTOCOL.md) · [Device checks](../podcasts/Tuned.md#on-the-iphone-17-pro) · [Previous benchmark](CADENCE20.md)

## Which setting to use

**For recorded podcasts use [TinyASR · 3 s · Bleep](PODCAST_PLAYBACK.md)** in Build 12. It covered 105 of 116 marked words with the first sound allowed and touched 4 of 120 clean clips in the Mac player. The earlier Nemotron default covered 89 and touched 9 on the same mix. On an existing phone, open **Settings → Advanced** to choose TinyASR. [Install the recommended build](../podcasts/README.md#prepare-a-mac) if that option is missing.

**For half a second or less**, use Nemotron at 500 ms or Tuned 20 ms at 250 ms. Coverage at 100 ms is still low. This report compares the shorter settings available before TinyASR joined the app. Its 938-word study and proposed modes use different scoring from the [Build 12 playback test](PODCAST_PLAYBACK.md#what-the-numbers-mean).

<!-- listener priorities begin -->
### Catch more words or have fewer interruptions?

**At 500 ms, Original caught 53 more words in time. Tuned raised 26 fewer extra alerts.** Both choices give the player the same half-second preview. The proposed **Safe** setting would use original Nemotron. **Accurate** would use Tuned 20 ms. I’d label the buttons **Catch more words** and **Fewer interruptions**. Neither model caught everything, and fewer alerts alone cannot establish overall accuracy.

![At 500 ms, Original caught 53 more words in time. Tuned raised 26 fewer extra alerts. The table below gives each model's results.](phone-tradeoffs.svg)

[Try the two priorities on the dashboard](LOCAL_DEMOS.md#dashboard) · [One-page PDF](../output/pdf/cutline-listening-choices.pdf) · [Listen to the same clips](LOCAL_DEMOS.md#blind-listening)

Read the columns separately. The green bars measure on-time mutes on **938 marked words**, allowing the opening sound. The orange bars count alerts with no matching label per hour in **8.92 hours of separate conversation**. A duplicate or an unmarked word can count as an extra alert. Several alerts can produce a single audible interruption. The two samples cannot give a single accuracy score. “Over alert limit” refers to the separate historical controls for that preview. The older 24.3 MB Earlybird was only replayed on fresh speech at 500 ms.

| Priority | Model and preview | In time | Whole word | Untouched | Extra alerts | Per hour |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Catch more words | Original Nemotron · 500 ms | 755 (80.5%) | 732 | 100 | 56 | 6.28 |
| Fewer interruptions | Tuned 20 ms · 500 ms | 702 (74.8%) | 684 | 222 | 30 | 3.36 |
| Compact research model | Earlybird · 500 ms | 663 (70.7%) | 659 | 266 | 43 | 4.82 |
| Compact finalist | Earlybird E02 · 500 ms | 652 (69.5%) | 594 | 271 | 26 | 2.91 |
| Over alert limit | Original Nemotron · 250 ms | 547 (58.3%) | 10 | 181 | 56 | 6.28 |
| Shorter preview | Tuned 20 ms · 250 ms | 610 (65.0%) | 312 | 234 | 34 | 3.81 |
| Over alert limit | Earlybird E02 · 250 ms | 554 (59.1%) | 201 | 341 | 34 | 3.81 |
| Over alert limit | Original Nemotron · 100 ms | 22 (2.3%) | 3 | 385 | 56 | 6.28 |
| Timing experiment | Tuned 20 ms · 100 ms | 173 (18.4%) | 15 | 389 | 20 | 2.24 |
| Over alert limit | Earlybird E02 · 100 ms | 143 (15.2%) | 13 | 469 | 29 | 3.25 |

**The two models miss different words.** At 500 ms, both covered 648 in time. Only Original covered 107, only Tuned covered 54 and neither covered 129. Tuned left 222 words completely untouched versus 100 for Original. The remaining misses include edits that started late or stopped early.

**How much might the gap vary?** Original's advantage was 5.7 percentage points (paired 95% interval 1.2 to 9.6, 34 speaker groups). It also raised 2.91 more extra alerts per hour (paired 95% interval 1.17 to 6.47, only 4 speaker pairs). Differences use unrounded rates.

Both proposed modes satisfy the two original alert limits. Only the two Nemotron versions have run in this iPhone player. Tuned checks for words every 20 ms. That interval is independent of the playback preview. The two priority buttons are a design proposal. The app still exposes the models separately.

### How much audio disappears?

**How many separate interruptions would play?** After combining overlapping mutes in the conversations, Original made **54 cuts** entirely outside marked words (40.68 seconds total). Tuned made **30** (22.80 seconds). These are gaps in playback. Some may fall on a word the transcript missed or during a pause. The table also counts extra audio removed around a correctly muted word.

**If you switched from Original to Tuned**, 41 of those gaps would play through and 17 new ones would appear elsewhere. A gap counts as new only if no mute in the other version overlaps it. Tuned made fewer such cuts in 11 of 16 conversations, Original in 2, with 3 ties. Those conversations include repeated speakers.

Each cell gives the number of extra alerts in that recording set and the seconds muted per hour **outside marked words**. That duration includes the edges of otherwise correct mutes. The whole sample matters. On ordinary speech the two proposed modes cut almost exactly the same amount of audio.

| Speech at 500 ms | Hours | Original Nemotron | Tuned 20 ms | Earlybird | Earlybird E02 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Conversation | 8.92 | 56 alerts · 5.10 s/h | 30 alerts · 3.12 s/h | 43 alerts · 4.11 s/h | 26 alerts · 2.72 s/h |
| Ordinary speech | 5.95 | 11 alerts · 1.28 s/h | 10 alerts · 1.29 s/h | 12 alerts · 1.38 s/h | 9 alerts · 1.06 s/h |
| Clean soundalikes | 1.08 | 11 alerts · 6.63 s/h | 3 alerts · 2.01 s/h | 8 alerts · 5.22 s/h | 4 alerts · 2.45 s/h |
<!-- listener priorities end -->

**Why the results differ by show.** Of Original’s 53 additional timely catches on the main benchmark at 500 ms, 37 came from the S-word and 16 from “damn.” The two F-word forms were nearly tied. [When every speaker group gets equal weight](#how-much-does-the-speaker-mix-matter), the two models are close. On the 22 marked words in spontaneous conversations, original and Tuned covered 11 and 12. Word boundaries there are uncertain. The alert counts provide more evidence. Original triggered 56 extra alerts to Tuned’s 30. Dropping any one of four speaker pairs still leaves 2.00 to 4.18 more alerts per hour for original. Neither transcript supported a nearby target or related word for 52 of the 56 and 27 of the 30. These are possible false alarms.

**What the shorter previews cost.** Tuned fell from 702 timely catches at 500 ms to 610 at 250 ms and 173 at 100 ms. Its whole-word mutes fell from 684 to 312 and 15. A podcast player can scan the upcoming half-second before a passage plays. That preview describes how much future speech is available. Actual time spent scanning depends on the model and device.

### Which options run on the phone?

The original and tuned detectors are already in build 6. The [iPhone check](../podcasts/Tuned.md#on-the-iphone-17-pro) used a local 50.97-second file in the foreground. Each Mac test used the same 91 target clips, totaling 431.42 seconds. Speed means seconds of audio processed per second of computation. Higher is faster. A dash means the detector has yet to run in this iPhone player.

<!-- model speeds begin -->
| 500 ms preview | Weights | Mac | iPhone 17 Pro |
| --- | ---: | ---: | ---: |
| Original Nemotron | 398.7 MB | 7.1× | 9.2× |
| Tuned 20 ms | 1,178.8 MB | 4.8× | 3.6× |
| Earlybird | 24.3 MB | 16.7× | — |
| Earlybird E02 | 26.3 MB | 4.5× | — |
<!-- model speeds end -->

The Mac used the app’s Swift code for both Nemotron variants and MLX for the compact models. Original and Tuned processed 80 ms packets. The compact detectors ran one update at a time. These measurements exclude scheduled pauses and cover different runtime implementations. The tests did not measure long-run heat, battery use, background playback or network stalls. The player hands off to another detector in the background.

**Why size and speed differ.** The older Earlybird used 6,304 updates for 431.42 seconds of audio. E02 used 25,216. At 500 ms, one E02 update took 3.77 ms on average versus 4.10 ms for the older detector. Four times as many updates offset that small per-update improvement. E02 needed less storage than either Nemotron and had lower measured Mac throughput than both. This comparison combines model and runtime differences.

**Can I trust the saved edits?** The three E02 settings produced the same edits in single-stream and batch replay on 272 of 273 clip and preview combinations. Every edit agreed at 250 and 500 ms. The [100 ms check](PHONE_REPLAY.md#check-differences-between-batch-and-single-stream-playback) found one difference on an exploratory clip. At 3.96 s, the streaming score was 0.00077 above the cutoff and the batch score was 0.00141 below it. Both gate implementations agreed on the same scores. The streaming edit ran from 3.88 to 4.20 s instead of 3.90 to 4.22 s. No catch, full-mute, untouched or extra-alert count changed. The tables retain the original batch decisions.

**Which Earlybird is which?** The older 24.3 MB model has a second classifier. [E02](EARLYBIRD_DISTILL.md) used five separate training runs on Modal. The three 26.3 MB finalists use labels alone at 100 ms, the Tuned teacher at 250 ms and the Original teacher at 500 ms. They run independently, with no teacher in the playback path. The full comparison keeps each model at the setting chosen on development speech.

**Could E02 be the quieter choice?** At 500 ms E02 raised 26 extra alerts in conversation, versus 30 for Tuned and 56 for Original. Removing [one of the four speaker pairs](#does-the-smaller-detector-interrupt-less-than-tuned) leaves E02 and Tuned tied on both catches and alerts. On 41 interview words, E02 caught 20 versus 26 for Tuned and 30 for Original. On the main benchmark it caught 50 fewer in time than Tuned and left 49 more untouched. Keep Tuned for fewer interruptions on the phone.

**How close did the smaller models get?** On the original research clock the earlier Earlybird reached 663 of 938 at 500 ms. E02 reached 648, with fewer clean-speech alerts. They needed 41 and 56 additional timely catches respectively to reach 704. Raising the earlier model’s cutoff reduced coverage at all three previews and still left too many soundalike alerts at 100 and 250 ms. For E02, [274 words never passed the selected score cutoff](EARLYBIRD_DISTILL.md#why-the-half-second-student-fell-behind). Perfect placement of the existing mutes could recover at most 16 more.

### What changed in longer podcast playback?

With earlier speech kept across ordered excerpts, Original covered **21 of 22** independent targets at 500 ms. Tuned and the older Earlybird each covered **16**, and E02 covered **15**. On the 77 exploratory targets the counts were 70, 66, 68 and 65 respectively. One podcast group supplies 16 of the 22 independent words. Other episodes may share speakers with the training set.

At 250 ms, E02 covered the same 17 independent and 62 exploratory targets with or without previous speech. Tuned covered 16 and 63 in sequence. Original covered 17 and 55. These are joined excerpts. They test continuity across speech, and cannot establish how the player would behave over an uninterrupted full episode.

When both paths stopped at exactly the same input boundary, original still gained one timely catch on the 22 independent targets and five on the other 77 at 500 ms from keeping earlier speech. Tuned gained zero and two. The earlier Earlybird stayed level on both. E02 lost one on the independent targets and gained one on the exploratory set. The intervals for those changes include zero. The evidence supports keeping state during playback, with no guarantee of a gain on the next episode. It cannot establish prediction before a word begins.

## Read the numbers

For a listening check, open the [blind player](LOCAL_DEMOS.md#blind-listening) over Tailscale or use the [offline playback instructions](PHONE_REPLAY.md#listen-without-model-names). Listen to each letter before revealing the models. There are four versions at 500 ms and three at 100 and 250 ms. The older 24.3 MB Earlybird only appears at 500 ms. It uses all 19 independent podcast excerpts plus five clean, public-domain-tagged soundalikes chosen because at least one model interrupted them at 500 ms. This deliberately emphasizes differences. Use the full control sets below to judge rates. The page plays saved audio with hard silence and no additional effects. It runs no detector, records no audio and keeps optional votes only in the current tab.

To follow the tradeoff on your phone, open [Tradeoffs](LOCAL_DEMOS.md#dashboard). Switch the listening priority to compare the two 500 ms models. Change **Target words** and **Extra alerts** independently to see how much each result depends on the recordings. [Phone choices](LOCAL_DEMOS.md#dashboard) shows the fully audible misses, partial cuts and opening sounds at each preview.

A timely mute must come from an alert for the correct class. The edit must cover the end of the first phoneme through the end of the word. A missing first-phoneme boundary requires a whole-word mute. Each alert receives credit for at most one target. A word with **no audio removed** is an untouched miss. The remainder of the unsuccessful cases include late cuts, cuts that stop too early and accidental coverage by other alerts.

The primary comparison keeps ordinary speech and clean soundalikes separate. Use raw historical alert counts to apply the [locked limits](EARLYBIRD_DISTILL_PROTOCOL.md). New controls measure unmatched alerts that actually touch audio, before merging adjacent edits. These two counts can differ if a detector triggers during end padding. An extra alert on positive or continuous audio can be a duplicate, a missed label or an unlisted variant.

### The phone and the research clocks

The deployed logic assumes that a podcast scan has finished before the audio plays. Original Nemotron can start its edit one lookahead before the decision and holds it until 240 ms afterward. Tuned reserves 20 ms at the start and can extend a cut as a word continues. The independent scorer matched the actual Swift editors in all 114 cases on the first 19 independent clips at three delays for both models. The Mac runs the same Swift detector code and exported weights on new speech. The original 938-word comparison reuses existing alerts. Only the short device test was actually run on the iPhone.

The equal-time simulation charges all models 8 ms of processing, adds a 20 ms reserve and rounds starts up to 10 ms. A 16 ms sensitivity test is saved too. Detector-specific end rules stay in place. The original benchmark had its own per-system costs. Switching the clock changes the time available to mute a word even when the alert is identical.

### How the opening sound changes the decision

At 250 ms, original Nemotron and Tuned differ by a single timely catch on the 22 independent podcast words, 17 versus 16. Require a mute within the first 60 ms as well and those counts become 5 versus 15. Require a whole-word mute and they become 1 versus 9. On the 938 familiar words the whole-word counts are 10 versus 312. **At 250 ms, Tuned generally starts muting earlier.**

At 500 ms, Original covered all 20 of its timely catches on those 22 words from the very beginning. Tuned and the earlier Earlybird each covered 16 whole words. E02 covered 15 whole words and one more with the first sound allowed. On the 77 exploratory words, both Nemotrons and E02 covered 64 by the deadline. Original left five completely untouched versus 13 for Tuned and E02. The earlier Earlybird covered 68 and left nine untouched. The lead changes by sample. Look at the [blind comparison](LOCAL_DEMOS.md#blind-listening) to judge the value of a partial mute.

<!-- phone evidence begin -->
### Original versus tuned on the earlier 938 words

Each pair lists **original / tuned**. These counts separate timing changes from changes in speech recognition.

| Delay | Prior costs | Equal 8 ms | Equal 16 ms | App rules | App untouched |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 ms | 10 / 156 | 11 / 161 | 7 / 142 | 22 / 173 | 385 / 389 |
| 250 ms | 412 / 602 | 433 / 607 | 363 / 596 | 547 / 610 | 181 / 234 |
| 500 ms | 741 / 700 | 743 / 700 | 739 / 698 | 755 / 702 | 100 / 222 |

### Playback tradeoffs on those same words

Here and below, app timing assumes a precomputed edit. Leaked seconds measure target audio audible after the first sound. Outside seconds measure audio removed outside marked words on these clips. Raw alerts are on the original ordinary / soundalike sets of 10.357 and 1.875 hours. Counts above either historical ceiling remain visible for comparison.

| Delay | Detector | Timely | Whole | Untouched | Leaked s | Outside s | Raw alerts | Within limits |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 ms | Original | 22 | 3 | 385 | 130.1 | 190.5 | 26 / 13 | No |
| 100 ms | Tuned | 173 | 15 | 389 | 114.4 | 117.1 | 24 / 4 | Yes |
| 100 ms | E02 finalist | 143 | 13 | 469 | 120.7 | 101.5 | 10 / 9 | No |
| 250 ms | Original | 547 | 10 | 181 | 52.3 | 214.1 | 26 / 13 | No |
| 250 ms | Tuned | 610 | 312 | 234 | 59.8 | 151.8 | 21 / 5 | Yes |
| 250 ms | E02 finalist | 554 | 201 | 341 | 77.3 | 123.2 | 16 / 7 | No |
| 500 ms | Original | 755 | 732 | 100 | 31.4 | 356.0 | 26 / 13 | Yes |
| 500 ms | Tuned | 702 | 684 | 222 | 50.6 | 297.4 | 20 / 5 | Yes |
| 500 ms | Earlybird | 663 | 659 | 266 | 59.1 | 252.7 | 26 / 12 | Yes |
| 500 ms | E02 finalist | 652 | 594 | 271 | 59.0 | 250.1 | 19 / 8 | Yes |

### Which words account for the gap?

The three delay columns show timely mutes for original / tuned under app rules on the earlier benchmark. The final four columns count available new examples. The short and long F-word forms use one shared detector class.

| Spelling | Old n | 100 ms | 250 ms | 500 ms | New 22 | Other 77 | Interviews | Conversations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `f***` | 192 | 7 / 47 | 118 / 142 | 156 / 156 | 3 | 17 | 10 | 4 |
| `f***ing` | 317 | 2 / 35 | 195 / 247 | 281 / 282 | 6 | 30 | 6 | 9 |
| `s***` | 295 | 13 / 88 | 212 / 197 | 251 / 214 | 10 | 18 | 16 | 3 |
| `b****` | 45 | 0 / 0 | 3 / 8 | 17 / 18 | 0 | 5 | 0 | 0 |
| `a******` | 11 | 0 / 1 | 2 / 4 | 6 / 4 | 0 | 0 | 0 | 0 |
| `d***` | 78 | 0 / 2 | 17 / 12 | 44 / 28 | 3 | 7 | 9 | 6 |

### How much does the speaker mix matter?

At 500 ms, three groups supplied 573 of 938 benchmark words and 33 of Original’s 53 extra timely catches over Tuned. Across all other groups Original still led 303 to 283. The lead nearly disappears when every group has equal weight. That gives the same influence to a single example as to hundreds. 15 of 34 groups supplied fewer than five words.

The first three count columns show which detector caught more within each group, then the on-time word totals in the three largest groups and the rest. The last three columns subtract the second model’s coverage from the first in percentage points, counting every word equally, counting each group equally, or dropping one group at a time and counting the remaining words equally. These are sensitivity checks using app timing. They do not change the selection criteria.

| ms | First / second | Groups first / second / tied | Largest 573 | Other 365 | By word | By group | Drop one group |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | Original / Tuned | 10 / 6 / 18 | 452 / 419 | 303 / 283 | +5.65 | -0.16 | +4.03 to +6.44 |
| 500 | Original / Earlybird | 12 / 5 / 17 | 452 / 394 | 303 / 269 | +9.81 | +0.98 | +7.41 to +11.41 |
| 500 | Original / E02 finalist | 14 / 5 / 15 | 452 / 386 | 303 / 266 | +10.98 | +9.70 | +9.87 to +11.88 |
| 500 | Tuned / E02 finalist | 17 / 5 / 12 | 419 / 386 | 283 / 266 | +5.33 | +9.85 | +3.78 to +6.31 |
| 250 | Original / Tuned | 4 / 17 / 13 | 314 / 353 | 233 / 257 | -6.72 | -12.85 | -7.38 to -6.25 |
| 250 | Tuned / E02 finalist | 16 / 5 / 13 | 353 / 316 | 257 / 238 | +5.97 | +5.22 | +3.63 to +7.25 |
| 100 | Original / Tuned | 3 / 19 / 12 | 10 / 104 | 12 / 69 | -16.10 | -16.07 | -16.72 to -15.22 |
| 100 | Tuned / E02 finalist | 11 / 10 / 13 | 104 / 77 | 69 / 66 | +3.20 | +2.96 | +1.16 to +4.43 |

### Independent speech

Pairs list **original / tuned**. The last columns compare the same targets. A positive difference favors original Nemotron. The interval is in percentage points, conditional on the few source groups represented. All timing and speech labels are automatic.

| Speech | ms | Timely, app | Equal 8 ms | Untouched, app | Only original / only tuned | Δ pp | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22 independent | 100 | 0 / 7 | 0 / 7 | 10 / 9 | 0 / 7 | -31.8 | -42.00 to +0.00 |
| 22 independent | 250 | 17 / 16 | 13 / 16 | 3 / 6 | 2 / 1 | +4.5 | +0.00 to +27.27 |
| 22 independent | 500 | 20 / 16 | 20 / 16 | 0 / 6 | 4 / 0 | +18.2 | +8.00 to +66.67 |
| 77 exploratory | 100 | 1 / 11 | 0 / 9 | 35 / 23 | 1 / 11 | -13.0 | -21.21 to -6.25 |
| 77 exploratory | 250 | 52 / 59 | 35 / 58 | 12 / 14 | 3 / 10 | -9.1 | -18.75 to +2.90 |
| 77 exploratory | 500 | 64 / 64 | 62 / 64 | 5 / 13 | 5 / 5 | +0.0 | -6.67 to +11.54 |
| Interviews | 100 | 0 / 6 | 0 / 5 | 16 / 20 | 0 / 6 | -14.6 | -16.67 to +0.00 |
| Interviews | 250 | 23 / 26 | 16 / 26 | 9 / 14 | 3 / 6 | -7.3 | -25.00 to +0.00 |
| Interviews | 500 | 30 / 26 | 30 / 26 | 6 / 14 | 6 / 2 | +9.8 | -12.50 to +16.67 |
| Conversations | 100 | 0 / 2 | 0 / 1 | 9 / 12 | 0 / 2 | -9.1 | -33.33 to +0.00 |
| Conversations | 250 | 10 / 12 | 8 / 12 | 9 / 10 | 1 / 3 | -9.1 | -14.63 to +0.00 |
| Conversations | 500 | 11 / 12 | 11 / 12 | 9 / 10 | 1 / 2 | -4.5 | -7.32 to +0.00 |

### Interrupted clean speech

Raw counts include end padding. Audible alerts touch a real sample. The agreed subset excludes one 5.58-second ordinary clip where the second recognizer transcribed ‘damn’ and the source transcript contained no target. Both original Nemotron and Earlybird predicted this word near 2.5 seconds. The remaining 4,919 ordinary clips have 5.944 hours of audio. All 840 soundalikes agreed. Rates, cuts, paired intervals and decisions use the full sets, keeping the ambiguous case. Multiple alerts can create a single cut.

| Speech | ms | Detector | Hours | Raw | Audible alerts | Agreed subset | Alerts/h | Cuts | Outside s/h | Original − tuned 95% / h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 100 | Original | 5.946 | 11 | 10 | 9 | 1.68 | 10 | 0.57 | -1.20 to +1.57 |
| Ordinary | 100 | Tuned | 5.946 | 9 | 9 | 9 | 1.51 | 9 | 0.60 | — |
| Ordinary | 100 | E02 finalist | 5.946 | 3 | 3 | 3 | 0.50 | 3 | 0.20 | — |
| Ordinary | 250 | Original | 5.946 | 11 | 10 | 9 | 1.68 | 10 | 0.82 | -1.36 to +1.32 |
| Ordinary | 250 | Tuned | 5.946 | 10 | 10 | 10 | 1.68 | 10 | 0.86 | — |
| Ordinary | 250 | E02 finalist | 5.946 | 8 | 8 | 7 | 1.35 | 8 | 0.62 | — |
| Ordinary | 500 | Original | 5.946 | 11 | 11 | 10 | 1.85 | 11 | 1.28 | -1.16 to +1.44 |
| Ordinary | 500 | Tuned | 5.946 | 10 | 10 | 10 | 1.68 | 10 | 1.29 | — |
| Ordinary | 500 | Earlybird | 5.946 | 12 | 12 | 11 | 2.02 | 12 | 1.38 | — |
| Ordinary | 500 | E02 finalist | 5.946 | 9 | 9 | 8 | 1.51 | 9 | 1.06 | — |
| Soundalikes | 100 | Original | 1.076 | 11 | 10 | 10 | 9.29 | 10 | 2.68 | +0.00 to +13.98 |
| Soundalikes | 100 | Tuned | 1.076 | 3 | 3 | 3 | 2.79 | 3 | 0.76 | — |
| Soundalikes | 100 | E02 finalist | 1.076 | 2 | 2 | 2 | 1.86 | 2 | 0.63 | — |
| Soundalikes | 250 | Original | 1.076 | 11 | 11 | 11 | 10.22 | 11 | 4.08 | +0.92 to +15.24 |
| Soundalikes | 250 | Tuned | 1.076 | 3 | 3 | 3 | 2.79 | 3 | 1.31 | — |
| Soundalikes | 250 | E02 finalist | 1.076 | 7 | 7 | 7 | 6.50 | 7 | 3.08 | — |
| Soundalikes | 500 | Original | 1.076 | 11 | 11 | 11 | 10.22 | 11 | 6.63 | +0.92 to +15.24 |
| Soundalikes | 500 | Tuned | 1.076 | 3 | 3 | 3 | 2.79 | 3 | 2.01 | — |
| Soundalikes | 500 | Earlybird | 1.076 | 8 | 8 | 8 | 7.43 | 8 | 5.22 | — |
| Soundalikes | 500 | E02 finalist | 1.076 | 4 | 4 | 4 | 3.72 | 4 | 2.45 | — |

### Does the compact model catch the same words?

App timing. Each pair shows **phone reference / smaller model**. The reference is original Nemotron at 500 ms and Tuned at the shorter delays. The exclusive catches identify different errors even if totals are similar. A positive difference means the reference caught more, in percentage points.

| Speech | ms | Compact | On time | Only one | Untouched | Δ pp | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier 938 | 100 | E02 finalist | 173 / 143 | 109 / 79 | 389 / 469 | +3.2 | -1.78 to +6.86 |
| Earlier 938 | 250 | E02 finalist | 610 / 554 | 150 / 94 | 234 / 341 | +6.0 | +1.58 to +10.15 |
| Earlier 938 | 500 | Earlybird | 755 / 663 | 153 / 61 | 100 / 266 | +9.8 | +4.03 to +14.49 |
| Earlier 938 | 500 | E02 finalist | 755 / 652 | 161 / 58 | 100 / 271 | +11.0 | +6.02 to +14.16 |
| 22 independent | 100 | E02 finalist | 7 / 6 | 4 / 3 | 9 / 11 | +4.5 | +0.00 to +6.00 |
| 22 independent | 250 | E02 finalist | 16 / 17 | 3 / 4 | 6 / 4 | -4.5 | -80.00 to +16.00 |
| 22 independent | 500 | Earlybird | 20 / 16 | 5 / 1 | 0 / 6 | +18.2 | +0.00 to +33.33 |
| 22 independent | 500 | E02 finalist | 20 / 16 | 5 / 1 | 0 / 5 | +18.2 | +0.00 to +24.00 |
| 77 exploratory | 100 | E02 finalist | 11 / 28 | 7 / 24 | 23 / 25 | -22.1 | -31.78 to -4.65 |
| 77 exploratory | 250 | E02 finalist | 59 / 62 | 3 / 6 | 14 / 14 | -3.9 | -12.82 to +3.45 |
| 77 exploratory | 500 | Earlybird | 64 / 68 | 3 / 7 | 5 / 9 | -5.2 | -12.66 to +5.88 |
| 77 exploratory | 500 | E02 finalist | 64 / 64 | 6 / 6 | 5 / 13 | +0.0 | -7.50 to +13.16 |
| Interviews | 100 | E02 finalist | 6 / 3 | 4 / 1 | 20 / 26 | +7.3 | +0.00 to +12.50 |
| Interviews | 250 | E02 finalist | 26 / 20 | 9 / 3 | 14 / 19 | +14.6 | +0.00 to +25.00 |
| Interviews | 500 | Earlybird | 30 / 26 | 8 / 4 | 6 / 15 | +9.8 | -12.50 to +16.67 |
| Interviews | 500 | E02 finalist | 30 / 20 | 11 / 1 | 6 / 21 | +24.4 | +0.00 to +30.00 |
| Conversations | 100 | E02 finalist | 2 / 2 | 0 / 0 | 12 / 10 | +0.0 | +0.00 to +0.00 |
| Conversations | 250 | E02 finalist | 12 / 8 | 4 / 0 | 10 / 14 | +18.2 | +0.00 to +22.22 |
| Conversations | 500 | Earlybird | 11 / 14 | 0 / 3 | 9 / 8 | -13.6 | -15.79 to +0.00 |
| Conversations | 500 | E02 finalist | 11 / 13 | 1 / 3 | 9 / 7 | -9.1 | -33.33 to +0.00 |

For the new clean recordings, positive differences mean the phone reference interrupted more often or removed more seconds per hour. Keep ordinary speech and soundalikes separate.

| Speech | ms | Compact | Alerts | Δ alerts/h | Paired 95% interval | Δ muted s/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 100 | E02 finalist | 9 / 3 | +1.01 | +0.14 to +2.06 | +0.39 |
| Ordinary | 250 | E02 finalist | 10 / 8 | +0.34 | -0.99 to +1.66 | +0.24 |
| Ordinary | 500 | Earlybird | 11 / 12 | -0.17 | -1.56 to +1.20 | -0.10 |
| Ordinary | 500 | E02 finalist | 11 / 9 | +0.34 | -1.11 to +1.70 | +0.23 |
| Soundalikes | 100 | E02 finalist | 3 / 2 | +0.93 | -2.25 to +3.96 | +0.13 |
| Soundalikes | 250 | E02 finalist | 3 / 7 | -3.72 | -9.04 to +0.00 | -1.77 |
| Soundalikes | 500 | Earlybird | 11 / 8 | +2.79 | -3.13 to +8.94 | +1.41 |
| Soundalikes | 500 | E02 finalist | 11 / 4 | +6.50 | +0.77 to +13.26 | +4.18 |

### Can the existing Earlybird meet the limits with a stricter cutoff?

This [secondary diagnostic](COMPACT_CUTOFF_PROTOCOL.md) holds the 24.3 MB classifier fixed and uses the historical research clock on all 938 words. Only the threshold changes. Both new cutoffs were set on development controls. Pairs in the alert columns show ordinary / soundalike counts. Gains and losses are relative to the existing cutoff. The last column checks both alert ceilings. The coverage minimum is separate.

| ms | Cutoff | Dev alerts | On time | Whole | Untouched | Test alerts | Extras | Gained / lost | Minimum | Alerts pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Existing | 20 / 6 | 103 | 1 | 364 | 23 / 15 | 11 | 0 / 0 | 149 | No |
| 100 | Raised | 12 / 5 | 61 | 1 | 424 | 15 / 12 | 8 | 0 / 42 | 149 | No |
| 100 | Strict | 9 / 3 | 35 | 1 | 476 | 12 / 9 | 6 | 0 / 68 | 149 | No |
| 250 | Existing | 16 / 9 | 575 | 125 | 304 | 28 / 12 | 14 | 0 / 0 | 572 | No |
| 250 | Raised | 10 / 6 | 495 | 70 | 382 | 16 / 10 | 10 | 0 / 80 | 572 | No |
| 250 | Strict | 9 / 4 | 469 | 62 | 406 | 14 / 10 | 9 | 0 / 106 | 572 | No |
| 500 | Existing | 17 / 9 | 663 | 659 | 266 | 26 / 12 | 14 | 0 / 0 | 704 | Yes |
| 500 | Raised | 13 / 7 | 639 | 635 | 290 | 20 / 10 | 11 | 0 / 24 | 704 | Yes |
| 500 | Strict | 9 / 4 | 568 | 566 | 364 | 12 / 10 | 8 | 1 / 96 | 704 | Yes |

### Details by source

Other timing holds word ends fixed for the interview phoneme check. For conversations it substitutes independent word and first-sound estimates where available. All source totals remain separate.

| Speech | ms | Detector | Timely | Whole | Untouched | Extra | Leaked s | Outside s | Other timing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22 independent | 100 | Original | 0 / 22 | 0 | 10 | 1 | 2.26 | 4.98 | — |
| 22 independent | 100 | Tuned | 7 / 22 | 0 | 9 | 0 | 1.90 | 2.28 | — |
| 22 independent | 100 | E02 finalist | 6 / 22 | 0 | 11 | 0 | 1.83 | 1.86 | — |
| 22 independent | 250 | Original | 17 / 22 | 1 | 3 | 1 | 0.66 | 5.73 | — |
| 22 independent | 250 | Tuned | 16 / 22 | 9 | 6 | 0 | 1.19 | 3.09 | — |
| 22 independent | 250 | E02 finalist | 17 / 22 | 7 | 4 | 0 | 0.61 | 3.25 | — |
| 22 independent | 500 | Original | 20 / 22 | 20 | 0 | 1 | 0.11 | 9.22 | — |
| 22 independent | 500 | Tuned | 16 / 22 | 16 | 6 | 0 | 1.19 | 6.50 | — |
| 22 independent | 500 | Earlybird | 16 / 22 | 16 | 6 | 0 | 0.81 | 5.38 | — |
| 22 independent | 500 | E02 finalist | 16 / 22 | 15 | 5 | 0 | 0.65 | 6.20 | — |
| 77 exploratory | 100 | Original | 1 / 77 | 0 | 35 | 1 | 10.73 | 16.64 | — |
| 77 exploratory | 100 | Tuned | 11 / 77 | 0 | 23 | 0 | 8.77 | 11.24 | — |
| 77 exploratory | 100 | E02 finalist | 28 / 77 | 2 | 25 | 0 | 6.23 | 10.76 | — |
| 77 exploratory | 250 | Original | 52 / 77 | 1 | 12 | 1 | 4.33 | 18.41 | — |
| 77 exploratory | 250 | Tuned | 59 / 77 | 30 | 14 | 0 | 4.06 | 13.87 | — |
| 77 exploratory | 250 | E02 finalist | 62 / 77 | 31 | 14 | 0 | 3.70 | 13.56 | — |
| 77 exploratory | 500 | Original | 64 / 77 | 61 | 5 | 1 | 2.20 | 29.74 | — |
| 77 exploratory | 500 | Tuned | 64 / 77 | 64 | 13 | 0 | 3.32 | 26.60 | — |
| 77 exploratory | 500 | Earlybird | 68 / 77 | 68 | 9 | 0 | 2.34 | 26.38 | — |
| 77 exploratory | 500 | E02 finalist | 64 / 77 | 61 | 13 | 1 | 3.35 | 26.16 | — |
| Interviews | 100 | Original | 0 / 41 | 0 | 16 | 2 | 4.84 | 10.18 | 0 |
| Interviews | 100 | Tuned | 6 / 41 | 0 | 20 | 1 | 3.92 | 4.71 | 4 |
| Interviews | 100 | E02 finalist | 3 / 41 | 0 | 26 | 0 | 4.92 | 3.75 | 3 |
| Interviews | 250 | Original | 23 / 41 | 1 | 9 | 2 | 1.73 | 11.30 | 20 |
| Interviews | 250 | Tuned | 26 / 41 | 11 | 14 | 1 | 2.15 | 6.47 | 26 |
| Interviews | 250 | E02 finalist | 20 / 41 | 7 | 19 | 0 | 3.02 | 4.97 | 18 |
| Interviews | 500 | Original | 30 / 41 | 30 | 6 | 2 | 1.10 | 17.10 | 30 |
| Interviews | 500 | Tuned | 26 / 41 | 26 | 14 | 1 | 2.15 | 12.34 | 26 |
| Interviews | 500 | Earlybird | 26 / 41 | 25 | 15 | 0 | 2.00 | 10.60 | 26 |
| Interviews | 500 | E02 finalist | 20 / 41 | 17 | 21 | 0 | 3.16 | 8.20 | 19 |
| Conversations | 100 | Original | 0 / 22 | 0 | 9 | 56 | 4.59 | 20.79 | 0 |
| Conversations | 100 | Tuned | 2 / 22 | 0 | 12 | 20 | 4.71 | 9.41 | 2 |
| Conversations | 100 | E02 finalist | 2 / 22 | 0 | 10 | 29 | 4.13 | 14.32 | 2 |
| Conversations | 250 | Original | 10 / 22 | 4 | 9 | 56 | 3.28 | 29.26 | 9 |
| Conversations | 250 | Tuned | 12 / 22 | 7 | 10 | 34 | 3.46 | 20.03 | 11 |
| Conversations | 250 | E02 finalist | 8 / 22 | 5 | 14 | 34 | 4.97 | 18.79 | 7 |
| Conversations | 500 | Original | 11 / 22 | 10 | 9 | 56 | 3.23 | 45.55 | 11 |
| Conversations | 500 | Tuned | 12 / 22 | 10 | 10 | 30 | 3.46 | 27.84 | 12 |
| Conversations | 500 | Earlybird | 14 / 22 | 12 | 8 | 43 | 2.80 | 36.67 | 13 |
| Conversations | 500 | E02 finalist | 13 / 22 | 12 | 7 | 26 | 2.71 | 24.23 | 12 |

### Stability when the audio starts a little later

The last column restricts the original start to clips where the recognizer agrees on the list of target words. The four offsets reuse the same words.

| Speech | ms | Detector | 0 / 20 / 40 / 60 ms | Always | Extra alerts by offset | ASR subset |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 22 independent | 100 | Original | 0 / 0 / 0 / 0 | 0 | 1 / 0 / 0 / 0 | 0 / 19 |
| 22 independent | 100 | Tuned | 7 / 6 / 5 / 7 | 5 | 0 / 0 / 0 / 0 | 7 / 19 |
| 22 independent | 100 | E02 finalist | 6 / 6 / 6 / 6 | 6 | 0 / 0 / 0 / 0 | 6 / 19 |
| 22 independent | 250 | Original | 17 / 17 / 17 / 17 | 13 | 1 / 0 / 0 / 0 | 15 / 19 |
| 22 independent | 250 | Tuned | 16 / 16 / 15 / 15 | 15 | 0 / 0 / 0 / 0 | 15 / 19 |
| 22 independent | 250 | E02 finalist | 17 / 17 / 17 / 17 | 17 | 0 / 0 / 0 / 0 | 15 / 19 |
| 22 independent | 500 | Original | 20 / 20 / 21 / 21 | 18 | 1 / 0 / 0 / 0 | 18 / 19 |
| 22 independent | 500 | Tuned | 16 / 17 / 17 / 17 | 16 | 0 / 0 / 0 / 0 | 15 / 19 |
| 22 independent | 500 | Earlybird | 16 / 17 / 17 / 17 | 16 | 0 / 0 / 0 / 0 | 15 / 19 |
| 22 independent | 500 | E02 finalist | 16 / 16 / 16 / 16 | 16 | 0 / 0 / 0 / 0 | 15 / 19 |
| 77 exploratory | 100 | Original | 1 / 2 / 1 / 1 | 0 | 1 / 1 / 1 / 1 | 1 / 74 |
| 77 exploratory | 100 | Tuned | 11 / 13 / 11 / 11 | 6 | 0 / 0 / 0 / 0 | 11 / 74 |
| 77 exploratory | 100 | E02 finalist | 28 / 28 / 27 / 26 | 25 | 0 / 0 / 0 / 0 | 28 / 74 |
| 77 exploratory | 250 | Original | 52 / 53 / 49 / 51 | 40 | 1 / 1 / 1 / 1 | 51 / 74 |
| 77 exploratory | 250 | Tuned | 59 / 57 / 57 / 58 | 56 | 0 / 0 / 0 / 0 | 58 / 74 |
| 77 exploratory | 250 | E02 finalist | 62 / 62 / 62 / 62 | 62 | 0 / 0 / 0 / 0 | 61 / 74 |
| 77 exploratory | 500 | Original | 64 / 67 / 62 / 62 | 59 | 1 / 1 / 1 / 1 | 63 / 74 |
| 77 exploratory | 500 | Tuned | 64 / 58 / 60 / 61 | 57 | 0 / 0 / 1 / 0 | 62 / 74 |
| 77 exploratory | 500 | Earlybird | 68 / 69 / 69 / 67 | 67 | 0 / 0 / 0 / 0 | 67 / 74 |
| 77 exploratory | 500 | E02 finalist | 64 / 64 / 64 / 64 | 64 | 1 / 1 / 1 / 1 | 63 / 74 |

### What if we allow less of the first sound?

A supplementary check on the very same app edits. The first three score columns tighten the original first-sound allowance to zero, at most 60 ms or at most 100 ms. They never allow audio beyond the marked first phoneme. The final column counts primary successes where the matched cut starts at least halfway through the marked word. Other overlapping edits could have covered it earlier. This changes no threshold, alert or recommendation rule.

| Speech | ms | Detector | Whole | ≤60 ms | ≤100 ms | First sound | At least halfway |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier 938 | 100 | Original | 3 | 3 | 3 | 22 | 11 |
| Earlier 938 | 100 | Tuned | 15 | 67 | 131 | 173 | 14 |
| Earlier 938 | 100 | E02 finalist | 13 | 57 | 93 | 143 | 13 |
| Earlier 938 | 250 | Original | 10 | 161 | 509 | 547 | 18 |
| Earlier 938 | 250 | Tuned | 312 | 527 | 570 | 610 | 4 |
| Earlier 938 | 250 | E02 finalist | 201 | 432 | 500 | 554 | 6 |
| Earlier 938 | 500 | Original | 732 | 732 | 747 | 755 | 4 |
| Earlier 938 | 500 | Tuned | 684 | 693 | 700 | 702 | 2 |
| Earlier 938 | 500 | Earlybird | 659 | 661 | 661 | 663 | 0 |
| Earlier 938 | 500 | E02 finalist | 594 | 623 | 638 | 652 | 1 |
| 22 independent | 100 | Original | 0 | 0 | 0 | 0 | 0 |
| 22 independent | 100 | Tuned | 0 | 2 | 5 | 7 | 1 |
| 22 independent | 100 | E02 finalist | 0 | 2 | 3 | 6 | 1 |
| 22 independent | 250 | Original | 1 | 5 | 16 | 17 | 2 |
| 22 independent | 250 | Tuned | 9 | 15 | 15 | 16 | 0 |
| 22 independent | 250 | E02 finalist | 7 | 16 | 16 | 17 | 0 |
| 22 independent | 500 | Original | 20 | 20 | 20 | 20 | 0 |
| 22 independent | 500 | Tuned | 16 | 16 | 16 | 16 | 0 |
| 22 independent | 500 | Earlybird | 16 | 16 | 16 | 16 | 0 |
| 22 independent | 500 | E02 finalist | 15 | 16 | 16 | 16 | 0 |
| 77 exploratory | 100 | Original | 0 | 0 | 1 | 1 | 0 |
| 77 exploratory | 100 | Tuned | 0 | 3 | 8 | 11 | 2 |
| 77 exploratory | 100 | E02 finalist | 2 | 14 | 23 | 28 | 3 |
| 77 exploratory | 250 | Original | 1 | 19 | 52 | 52 | 3 |
| 77 exploratory | 250 | Tuned | 30 | 52 | 57 | 59 | 0 |
| 77 exploratory | 250 | E02 finalist | 31 | 55 | 59 | 62 | 0 |
| 77 exploratory | 500 | Original | 61 | 61 | 64 | 64 | 0 |
| 77 exploratory | 500 | Tuned | 64 | 64 | 64 | 64 | 0 |
| 77 exploratory | 500 | Earlybird | 68 | 68 | 68 | 68 | 0 |
| 77 exploratory | 500 | E02 finalist | 61 | 63 | 64 | 64 | 0 |
| Interviews | 100 | Original | 0 | 0 | 0 | 0 | 0 |
| Interviews | 100 | Tuned | 0 | 3 | 4 | 6 | 1 |
| Interviews | 100 | E02 finalist | 0 | 0 | 1 | 3 | 0 |
| Interviews | 250 | Original | 1 | 6 | 16 | 23 | 0 |
| Interviews | 250 | Tuned | 11 | 19 | 24 | 26 | 0 |
| Interviews | 250 | E02 finalist | 7 | 15 | 18 | 20 | 1 |
| Interviews | 500 | Original | 30 | 30 | 30 | 30 | 0 |
| Interviews | 500 | Tuned | 26 | 26 | 26 | 26 | 0 |
| Interviews | 500 | Earlybird | 25 | 26 | 26 | 26 | 0 |
| Interviews | 500 | E02 finalist | 17 | 19 | 20 | 20 | 0 |
| Conversations | 100 | Original | 0 | 0 | 0 | 0 | 0 |
| Conversations | 100 | Tuned | 0 | 1 | 1 | 2 | 1 |
| Conversations | 100 | E02 finalist | 0 | 1 | 1 | 2 | 1 |
| Conversations | 250 | Original | 4 | 8 | 8 | 10 | 1 |
| Conversations | 250 | Tuned | 7 | 9 | 9 | 12 | 1 |
| Conversations | 250 | E02 finalist | 5 | 6 | 6 | 8 | 0 |
| Conversations | 500 | Original | 10 | 10 | 10 | 11 | 0 |
| Conversations | 500 | Tuned | 10 | 11 | 11 | 12 | 0 |
| Conversations | 500 | Earlybird | 12 | 12 | 13 | 14 | 0 |
| Conversations | 500 | E02 finalist | 12 | 12 | 12 | 13 | 0 |

### Does another recognizer still transcribe the word?

Parakeet transcribed each uncut clip and the same audio silenced at the saved app boundaries. Count only target classes it recognized before the cut, up to the marked count in that clip. Lower is better. Classes can repeat, so these are counts per clip without a word-to-word alignment. The last column counts extra class predictions absent from the uncut output, including repeated predictions.

| Speech | ms | Detector | Still transcribed / before | Also after reference mute | New predictions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 22 independent | 100 | Original | 16 / 20 | 3 | 1 |
| 22 independent | 100 | Tuned | 11 / 20 | 2 | 0 |
| 22 independent | 100 | E02 finalist | 10 / 20 | 3 | 0 |
| 22 independent | 250 | Original | 6 / 20 | 3 | 0 |
| 22 independent | 250 | Tuned | 4 / 20 | 0 | 0 |
| 22 independent | 250 | E02 finalist | 6 / 20 | 2 | 0 |
| 22 independent | 500 | Original | 0 / 20 | 0 | 0 |
| 22 independent | 500 | Tuned | 4 / 20 | 0 | 0 |
| 22 independent | 500 | Earlybird | 4 / 20 | 0 | 0 |
| 22 independent | 500 | E02 finalist | 3 / 20 | 0 | 0 |
| 77 exploratory | 100 | Original | 73 / 76 | 3 | 0 |
| 77 exploratory | 100 | Tuned | 63 / 76 | 3 | 0 |
| 77 exploratory | 100 | E02 finalist | 32 / 76 | 3 | 0 |
| 77 exploratory | 250 | Original | 27 / 76 | 2 | 0 |
| 77 exploratory | 250 | Tuned | 17 / 76 | 1 | 0 |
| 77 exploratory | 250 | E02 finalist | 15 / 76 | 2 | 0 |
| 77 exploratory | 500 | Original | 8 / 76 | 0 | 0 |
| 77 exploratory | 500 | Tuned | 13 / 76 | 0 | 0 |
| 77 exploratory | 500 | Earlybird | 8 / 76 | 1 | 0 |
| 77 exploratory | 500 | E02 finalist | 13 / 76 | 3 | 0 |

As a check, silence every marked word exactly, then add the indicated padding in milliseconds. Some words can still be predicted from context or audio outside an imprecise label. These predictions cannot establish what a human listener heard. Padding is a diagnostic only, with no effect on the cuts or scores above.

| Speech | Before / marked | Exact mute | 120 earlier | 120 later | 120 both | 240 both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 22 independent | 20 / 22 | 4 | 0 | 1 | 0 | 0 |
| 77 exploratory | 76 / 77 | 3 | 2 | 2 | 0 | 0 |

### Does keeping previous speech change outcomes?

Only the joined excerpts are used in the context column. Compare the very same target and packet phase, with earlier speech and later audio replacing the clip boundary.

| Speech | ms | Detector | Isolated | In context | Gained | Lost | Untouched | Δ open |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22 in context | 100 | Original | 0 | 1 | 1 | 0 | 7 | -3 |
| 22 in context | 100 | Tuned | 7 | 5 | 0 | 2 | 9 | +0 |
| 22 in context | 100 | E02 finalist | 6 | 6 | 0 | 0 | 11 | +0 |
| 22 in context | 250 | Original | 17 | 17 | 1 | 1 | 1 | -2 |
| 22 in context | 250 | Tuned | 16 | 16 | 0 | 0 | 6 | +0 |
| 22 in context | 250 | E02 finalist | 17 | 17 | 0 | 0 | 4 | +0 |
| 22 in context | 500 | Original | 20 | 21 | 2 | 1 | 1 | +1 |
| 22 in context | 500 | Tuned | 16 | 16 | 0 | 0 | 6 | +0 |
| 22 in context | 500 | Earlybird | 16 | 16 | 0 | 0 | 6 | +0 |
| 22 in context | 500 | E02 finalist | 16 | 15 | 0 | 1 | 6 | +1 |
| 77 in context | 100 | Original | 1 | 2 | 1 | 0 | 29 | -6 |
| 77 in context | 100 | Tuned | 11 | 13 | 5 | 3 | 25 | +2 |
| 77 in context | 100 | E02 finalist | 28 | 26 | 2 | 4 | 25 | +0 |
| 77 in context | 250 | Original | 52 | 55 | 6 | 3 | 4 | -8 |
| 77 in context | 250 | Tuned | 59 | 63 | 5 | 1 | 12 | -2 |
| 77 in context | 250 | E02 finalist | 62 | 62 | 0 | 0 | 12 | -2 |
| 77 in context | 500 | Original | 64 | 70 | 7 | 1 | 0 | -5 |
| 77 in context | 500 | Tuned | 64 | 66 | 4 | 2 | 11 | -2 |
| 77 in context | 500 | Earlybird | 68 | 68 | 0 | 0 | 9 | +0 |
| 77 in context | 500 | E02 finalist | 64 | 65 | 1 | 0 | 12 | -1 |

### Can preceding speech alone explain a change?

In this supplementary check each detector either resets before a target excerpt or carries state from the earlier excerpts. Verify identical samples and identical input timing. In both paths keep only alerts and extension decisions through the last complete 80 ms packet inside the clip. Reapply the same app edits and target matching on that window. This removes evidence from the next excerpt and from artificial trailing silence. Some near-end words become harder in both paths. Compare only within each row. The interval is for the change in percentage points with earlier speech.

| Speech | ms | Detector | Reset | Kept history | Gained | Lost | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 22 independent | 100 | Original | 0 | 1 | 1 | 0 | +0.00 to +6.00 |
| 22 independent | 100 | Tuned | 7 | 5 | 0 | 2 | -12.00 to +0.00 |
| 22 independent | 100 | E02 finalist | 6 | 6 | 0 | 0 | +0.00 to +0.00 |
| 22 independent | 250 | Original | 14 | 14 | 1 | 1 | +0.00 to +0.00 |
| 22 independent | 250 | Tuned | 15 | 15 | 0 | 0 | +0.00 to +0.00 |
| 22 independent | 250 | E02 finalist | 15 | 15 | 0 | 0 | +0.00 to +0.00 |
| 22 independent | 500 | Original | 17 | 18 | 2 | 1 | -5.88 to +42.86 |
| 22 independent | 500 | Tuned | 15 | 15 | 0 | 0 | +0.00 to +0.00 |
| 22 independent | 500 | Earlybird | 13 | 13 | 0 | 0 | +0.00 to +0.00 |
| 22 independent | 500 | E02 finalist | 13 | 12 | 0 | 1 | -50.00 to +0.00 |
| 77 exploratory | 100 | Original | 1 | 2 | 1 | 0 | +0.00 to +4.44 |
| 77 exploratory | 100 | Tuned | 11 | 13 | 5 | 3 | -3.33 to +6.15 |
| 77 exploratory | 100 | E02 finalist | 28 | 26 | 2 | 4 | -9.23 to +3.64 |
| 77 exploratory | 250 | Original | 46 | 48 | 5 | 3 | -4.55 to +8.05 |
| 77 exploratory | 250 | Tuned | 58 | 62 | 5 | 1 | -1.85 to +10.42 |
| 77 exploratory | 250 | E02 finalist | 61 | 61 | 0 | 0 | +0.00 to +0.00 |
| 77 exploratory | 500 | Original | 57 | 62 | 6 | 1 | +0.00 to +15.15 |
| 77 exploratory | 500 | Tuned | 62 | 64 | 5 | 3 | -5.77 to +8.06 |
| 77 exploratory | 500 | Earlybird | 62 | 62 | 0 | 0 | +0.00 to +0.00 |
| 77 exploratory | 500 | E02 finalist | 60 | 61 | 1 | 0 | +0.00 to +6.38 |

Carried state includes detector history, the refractory interval after an alert and potentially the transcript decoder. The comparison cannot distinguish language context from an acoustic cache, a different amount of warm-up or a gate already in progress.

### What the original spelling fallback contributes

For the original detector, these arrows compare its sound checks alone with all checks, including spelling. The fallback can trigger an edit after the first-sound deadline.

| Speech | ms | Timely | Untouched | Extra alerts | Δ outside s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 22 independent | 100 | 0 → 0 | 10 → 10 | 1 → 1 | +0.0 |
| 22 independent | 250 | 17 → 17 | 3 → 3 | 1 → 1 | +0.0 |
| 22 independent | 500 | 20 → 20 | 0 → 0 | 1 → 1 | +0.0 |
| 77 exploratory | 100 | 1 → 1 | 35 → 35 | 1 → 1 | +1.1 |
| 77 exploratory | 250 | 52 → 52 | 14 → 12 | 1 → 1 | +1.6 |
| 77 exploratory | 500 | 63 → 64 | 9 → 5 | 1 → 1 | +2.2 |
| Conversations | 100 | 0 → 0 | 9 → 9 | 56 → 56 | +0.0 |
| Conversations | 250 | 10 → 10 | 9 → 9 | 56 → 56 | +0.0 |
| Conversations | 500 | 11 → 11 | 9 → 9 | 56 → 56 | +0.0 |
| 22 in context | 100 | 1 → 1 | 7 → 7 | 5 → 6 | +0.3 |
| 22 in context | 250 | 17 → 17 | 1 → 1 | 5 → 6 | +0.5 |
| 22 in context | 500 | 21 → 21 | 1 → 1 | 5 → 6 | +0.7 |
| 77 in context | 100 | 2 → 2 | 30 → 29 | 23 → 24 | +2.0 |
| 77 in context | 250 | 55 → 55 | 6 → 4 | 23 → 24 | +2.6 |
| 77 in context | 500 | 68 → 70 | 5 → 0 | 23 → 24 | +3.2 |

### Extra alerts during unbroken conversations

The fifth column counts alerts without support from either the source transcript or a second recognizer. A nearby target or related word in either transcript provides support. All extra alerts remain in the totals.

| ms | Detector | Extra | Extra/h | Neither transcript | No extras / 16 | Max in one | Outside s/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | Original | 56 | 6.28 | 52 | 3 | 17 | 2.33 |
| 100 | Tuned | 20 | 2.24 | 18 | 7 | 5 | 1.06 |
| 100 | E02 finalist | 29 | 3.25 | 28 | 5 | 10 | 1.60 |
| 250 | Original | 56 | 6.28 | 52 | 3 | 17 | 3.28 |
| 250 | Tuned | 34 | 3.81 | 31 | 2 | 11 | 2.24 |
| 250 | E02 finalist | 34 | 3.81 | 32 | 4 | 12 | 2.11 |
| 500 | Original | 56 | 6.28 | 52 | 3 | 17 | 5.10 |
| 500 | Tuned | 30 | 3.36 | 27 | 3 | 10 | 3.12 |
| 500 | Earlybird | 43 | 4.82 | 40 | 4 | 17 | 4.11 |
| 500 | E02 finalist | 26 | 2.91 | 25 | 6 | 8 | 2.72 |

Subtract the other detector’s rate from original Nemotron’s. Positive means more interruptions or more surrounding audio lost with original. Each of the four speaker pairs stays together, including conversations with zero targets. The leave-one-out range drops one pair at a time. These small-sample intervals describe this material only.

| ms | Compared with | Δ extras/h | Paired 95% interval | Leave one pair out | Δ outside s/h |
| --- | --- | ---: | ---: | ---: | ---: |
| 100 | Tuned | +4.03 | +1.13 to +9.54 | +2.85 to +6.27 | +1.27 |
| 100 | E02 finalist | +3.03 | +0.00 to +9.20 | +1.00 to +4.70 | +0.73 |
| 250 | Tuned | +2.47 | +0.57 to +5.79 | +1.57 to +3.83 | +1.03 |
| 250 | E02 finalist | +2.47 | -0.42 to +7.50 | +0.71 to +4.09 | +1.17 |
| 500 | Tuned | +2.91 | +1.17 to +6.47 | +2.00 to +4.18 | +1.98 |
| 500 | Earlybird | +1.46 | -0.78 to +4.94 | -0.14 to +2.62 | +0.99 |
| 500 | E02 finalist | +3.36 | +0.84 to +8.52 | +2.00 to +4.74 | +2.39 |

### Does the smaller detector interrupt less than Tuned?

At 500 ms, the 16 conversations come from just four speaker pairs. Each row collects all of one pair’s recordings. The numbers show **words muted in time / extra alerts**. A lower second number means fewer unmatched alerts.

| Hours | Marked | Original | Tuned | Earlybird | E02 finalist |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3.18 | 1 | 1 / 5 | 1 / 3 | 1 / 3 | 1 / 1 |
| 2.80 | 6 | 4 / 12 | 4 / 7 | 5 / 15 | 4 / 11 |
| 1.91 | 2 | 0 / 22 | 0 / 10 | 0 / 8 | 1 / 6 |
| 1.03 | 13 | 6 / 17 | 7 / 10 | 8 / 17 | 7 / 8 |

Tuned minus E02 was +0.45 extra alerts per hour (paired 95% interval -0.86 to +2.04). Excluding the 1.91-hour pair leaves Tuned and E02 tied on both counts. This sample cannot reliably distinguish their interruption rates. See [the speaker mix](#how-much-does-the-speaker-mix-matter) for the comparison on the larger benchmark.

### Swift replay on the Mac

All three delays share one scan. Count only the original start of each clip and divide its duration by active computation time, including the final flush and excluding deliberately scheduled pauses. An 80 ms packet contains four decisions for Tuned. A slow packet need not cause a stall when the player is ahead. These Mac measurements cannot establish sustained iPhone throughput or battery use.

| Speech | Detector | Audio s | Speed | Mean ms / packet | Over 80 ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 91 target clips | Original | 431.4 | 7.1× | 9.93 | 0 / 6154 |
| 91 target clips | Tuned | 431.4 | 4.8× | 14.56 | 0 / 6154 |
| Interviews | Original | 399.8 | 10.0× | 7.50 | 0 / 5314 |
| Interviews | Tuned | 399.8 | 5.3× | 14.14 | 1 / 5314 |
| Ordinary | Original | 21404.9 | 6.2× | 11.09 | 8 / 308771 |
| Ordinary | Tuned | 21404.9 | 4.3× | 16.23 | 51 / 308771 |
| Soundalikes | Original | 3874.5 | 8.3× | 8.40 | 3 / 55474 |
| Soundalikes | Tuned | 3874.5 | 5.1× | 13.81 | 11 / 55474 |
| Conversations | Original | 32120.3 | 6.6× | 12.12 | 54 / 401639 |
| Conversations | Tuned | 32120.3 | 5.1× | 15.73 | 27 / 401639 |
| Joined excerpts | Original | 15892.1 | 6.5× | 12.34 | 10 / 198812 |
| Joined excerpts | Tuned | 15892.1 | 6.4× | 12.49 | 15 / 198812 |

### Incremental compact detector on the Mac

Warm single-stream time through the decision on the same 91 podcast clips, excluding deliberate pauses. The earlier direct model was timed while the Mac was also replaying a phone reference. The E02 checks run in sequence. The compact test rounds the end flush to a multiple of four 80 ms packets. Swift rounds to one packet. Speed counts audio seconds per second of computation. Same means identical class and time in both serial and batch processing.

| Model | Preview ms | Hop ms | Packets | Mean ms | p50 ms | p95 ms | p99 ms | Over hop | Speed | Same / serial / batch | Clip edits differ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| direct | 500 | 80 | 6304 | 4.10 | 2.83 | 9.94 | 12.85 | 0 | 16.7× | 84 / 84 / 84 | 0 |
| labels-4 | 100 | 20 | 25216 | 3.97 | 3.82 | 5.82 | 8.19 | 14 | 4.3× | 63 / 64 / 64 | 1 |
| original-4 | 500 | 20 | 25216 | 3.77 | 3.77 | 5.08 | 7.28 | 16 | 4.5× | 81 / 81 / 81 | 0 |
| rapid-6 | 250 | 20 | 25216 | 3.75 | 3.75 | 5.06 | 6.83 | 22 | 4.6× | 80 / 80 / 80 | 0 |

### Student comparison on the familiar benchmark

These tables use the [predeclared compact target](EARLYBIRD_DISTILL_PROTOCOL.md). The compact detector pays 8 ms for every 20 ms update. The earlier leaders keep their historical costs. Count the first sound as permitted and use the 10 ms edit grid. A finalist needs at least 95% of the leader’s timely catches and must meet both alert limits. The player comparison above gives the detector time to scan ahead.

| ms | Development pick · epoch | Timely / minimum | Ordinary / max | Similar / max | Result |
| --- | --- | ---: | ---: | ---: | ---: |
| 500 | Original · 4 | 648 / 704 | 19 / 26 | 8 / 13 | Below 95% |
| 250 | Tuned · 6 | 546 / 572 | 16 / 21 | 7 / 5 | Over limit |
| 100 | Labels only · 4 | 123 / 149 | 10 / 24 | 9 / 4 | Over limit |

### Comparing the chosen compact models with the previous leaders

At 500 ms the reference is Original. At 250 and 100 ms it is Tuned. A gain is a word only the compact detector covered in time. A loss is the reverse. The interval is the paired difference in percentage points from 5,000 resamples of the 34 speaker groups. The last column charges the compact detector 12 or 20 ms per update without changing its rules.

| ms | Leader | Compact | Gains | Losses | Net | 95% interval | 12 / 20 ms cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 741 | 648 | 62 | 155 | -93 | -13.2 to -5.2 | 646 / 646 |
| 250 | 602 | 546 | 95 | 151 | -56 | -10.0 to -1.7 | 533 / 533 |
| 100 | 156 | 123 | 65 | 98 | -33 | -6.9 to +0.7 | 99 / 99 |

### Why a marked word was missed

The first three columns after the preview divide the missed deadlines into disjoint groups. Untouched words and extra alerts describe different outcomes. Extra alerts here are unmatched on clips containing target words. Leaked time counts target audio that remained after the opening sound.

| ms | No match | Started late | Stopped early | Untouched | Extra alerts | Leaked s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 274 | 13 | 3 | 271 | 12 | 59.07 |
| 250 | 337 | 51 | 4 | 344 | 9 | 77.80 |
| 100 | 440 | 374 | 1 | 469 | 11 | 124.08 |

### Would more time to edit close the gap?

For every unmatched target, the correct class score stayed below the frozen cutoff from the labeled start through one second after the end, or until the clip ran out. The check replays the saved scores without changing a threshold. No unmatched case here is explained by a second class winning, another word claiming an alert or the 720 ms cooldown.

| ms | Below cutoff | All matches | Only leader on time | Of those below cutoff | Late | Short |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 274 | 664 | 155 | 145 | 9 | 1 |
| 250 | 337 | 601 | 151 | 122 | 27 | 2 |
| 100 | 440 | 498 | 98 | 59 | 39 | 0 |

**At 500 ms the existing matches can cover at most 664 words**, even if all 13 late starts and three short cuts become perfect. That would still leave 40 to reach 704. This is a bound for these alerts and labels. It gives full credit even to a decision that was too late to use in the player.

Of Original’s 741 timely catches, 726 came directly from sound and 15 needed its acoustic recheck. Earlybird E02 kept 579 and seven respectively. That leaves 147 direct and eight rechecked catches that only the larger model made. The [spelling fallback](../podcasts/Tuned.md#which-check-triggered-each-timely-edit) contributed no extra timely catch on this clock. Its absence in the student cannot account for these losses. This comparison cannot isolate the effect of model size, targets or calibration.

### What each training run contributed

The asterisk marks the pick frozen on 9,196 development clips with 764 targets. The labels-only control uses the same architecture. Original provides three acoustic scores on aligned ticks. Tuned provides all 15 tasks at every tick. Both averages the two teaching losses. Both + features also predicts intermediate activations. Epoch four updates just the classifier. Epoch six includes two passes updating the speech network. One training seed limits conclusions about reproducibility.

| ms | Teacher | Epoch | Timely | Untouched | Ordinary | Similar | Result |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | Labels only | 6 | 600 | 333 | 18 | 6 | Below 95% |
| 500 | Original * | 4 | 648 | 271 | 19 | 8 | Below 95% |
| 500 | Tuned | 6 | 594 | 338 | 15 | 6 | Below 95% |
| 500 | Both | 6 | 631 | 289 | 17 | 5 | Below 95% |
| 500 | Both + features | 4 | 634 | 286 | 15 | 7 | Below 95% |
| 250 | Labels only | 6 | 531 | 349 | 17 | 6 | Over limit |
| 250 | Original | 6 | 559 | 336 | 16 | 8 | Over limit |
| 250 | Tuned * | 6 | 546 | 344 | 16 | 7 | Over limit |
| 250 | Both | 6 | 514 | 323 | 14 | 4 | Below 95% |
| 250 | Both + features | 6 | 526 | 320 | 15 | 5 | Below 95% |
| 100 | Labels only * | 4 | 123 | 469 | 10 | 9 | Over limit |
| 100 | Original | 6 | 106 | 438 | 11 | 7 | Over limit |
| 100 | Tuned | 6 | 94 | 401 | 17 | 9 | Over limit |
| 100 | Both | 4 | 107 | 449 | 15 | 5 | Over limit |
| 100 | Both + features | 4 | 114 | 433 | 11 | 5 | Over limit |

### Did the teachers change which words were caught?

Read each arrow as a change from the first training run to the second, keeping the same 938 words. Positive net catches are helpful. Positive alert changes are unwanted. The paired intervals describe speaker variation for each comparison, without adjustment for multiple comparisons. Each run kept its own development-selected epoch and rule.

| ms | Comparison | Gained | Lost | Net | 95% interval, pp | Δ ordinary / similar |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 500 | Labels only → Original | 88 | 40 | +48 | +1.8 to +7.7 | +1 / +2 |
| 500 | Labels only → Tuned | 28 | 34 | -6 | -2.5 to +0.7 | -3 / +0 |
| 500 | Labels only → Both | 54 | 23 | +31 | +1.1 to +5.1 | -1 / -1 |
| 500 | Labels only → Both + features | 76 | 42 | +34 | -1.1 to +7.0 | -3 / +1 |
| 500 | Both → Both + features | 55 | 52 | +3 | -5.1 to +4.6 | -2 / +2 |
| 250 | Labels only → Original | 57 | 29 | +28 | +1.7 to +4.2 | -1 / +2 |
| 250 | Labels only → Tuned | 36 | 21 | +15 | +0.5 to +3.4 | -1 / +1 |
| 250 | Labels only → Both | 39 | 56 | -17 | -4.6 to +1.5 | -3 / -2 |
| 250 | Labels only → Both + features | 45 | 50 | -5 | -4.0 to +3.4 | -2 / -1 |
| 250 | Both → Both + features | 28 | 16 | +12 | +0.1 to +3.0 | +1 / +1 |
| 100 | Labels only → Original | 31 | 48 | -17 | -5.2 to +0.9 | +1 / -2 |
| 100 | Labels only → Tuned | 33 | 62 | -29 | -5.9 to -1.5 | +7 / +0 |
| 100 | Labels only → Both | 17 | 33 | -16 | -3.6 to -0.4 | +5 / -4 |
| 100 | Labels only → Both + features | 23 | 32 | -9 | -3.0 to +0.7 | +1 / -4 |
| 100 | Both → Both + features | 15 | 8 | +7 | -0.2 to +2.4 | -4 / +0 |

### What if we tighten the alert budget?

Both policies were frozen before testing. Each cell gives timely catches followed by ordinary and soundalike alerts. Tighter development limits can select a different epoch, evidence mix, amount of smoothing or threshold. The test limits are the same for both. A tighter development budget can still produce more errors on another sample. These checks do not replace the primary picks.

| ms | Teacher | Epochs | Primary | Stricter | Stricter result |
| --- | --- | ---: | ---: | ---: | ---: |
| 500 | Labels only | 6 → 6 | 600 · 18 / 6 | 567 · 13 / 5 | Below 95% |
| 500 | Original | 4 → 6 | 648 · 19 / 8 | 609 · 17 / 8 | Below 95% |
| 500 | Tuned | 6 → 4 | 594 · 15 / 6 | 561 · 11 / 5 | Below 95% |
| 500 | Both | 6 → 6 | 631 · 17 / 5 | 589 · 15 / 4 | Below 95% |
| 500 | Both + features | 4 → 6 | 634 · 15 / 7 | 567 · 13 / 6 | Below 95% |
| 250 | Labels only | 6 → 6 | 531 · 17 / 6 | 516 · 12 / 5 | Below 95% |
| 250 | Original | 6 → 6 | 559 · 16 / 8 | 513 · 17 / 8 | Over limit |
| 250 | Tuned | 6 → 6 | 546 · 16 / 7 | 504 · 13 / 4 | Below 95% |
| 250 | Both | 6 → 6 | 514 · 14 / 4 | 503 · 10 / 3 | Below 95% |
| 250 | Both + features | 6 → 6 | 526 · 15 / 5 | 473 · 9 / 6 | Over limit |
| 100 | Labels only | 4 → 4 | 123 · 10 / 9 | 104 · 9 / 7 | Over limit |
| 100 | Original | 6 → 4 | 106 · 11 / 7 | 66 · 6 / 3 | Below 95% |
| 100 | Tuned | 6 → 4 | 94 · 17 / 9 | 82 · 11 / 7 | Over limit |
| 100 | Both | 4 → 4 | 107 · 15 / 5 | 75 · 7 / 4 | Below 95% |
| 100 | Both + features | 4 → 4 | 114 · 11 / 5 | 72 · 8 / 4 | Below 95% |
<!-- phone evidence end -->

## Where the new speech comes from

- **Independent podcast groups.** The [NaturalVoices release](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h) and [source tags](https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv) identify episodes missing from the old inventory. Check available speaker links and PCM hashes against prior splits. Four unlinked-to-training groups contribute 22 targets. One group supplies 16. A second recognizer agreed on 19. Missing links for a further 15 episodes make their 77 targets exploratory. Results stay separate. All 99 first phonemes were aligned automatically. No manual listening labels were used.
- **Clean speech.** Use 4,920 ordinary excerpts (5.95 hours, 108 groups) and 840 deliberately confusable excerpts (1.08 hours, 76 groups). These are distinct stress tests. Treat the soundalike rate as conditional on this enriched set.
- **Continuous conversation.** The Agentic Data Company, [Open Yap 1K](https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k/tree/b4b4a69af6ede56b387487bfc1404216e21a1748), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Downmix both sides, resample to 16 kHz and retain all 16 conversations, 8.92 hours of speech from four speaker pairs. One conversation supplies 13 of the 22 words. Of 20 words with a second automatic alignment, only nine starts matched within 80 ms. Favor interruption counts over small differences in timely mutes here. A supplementary check uses a second recognizer on four seconds around each unmatched alert and looks for target words or related forms touching the edit within 120 ms. Keep the original counts.
- **Sensitivity to shifting the start.** For each new podcast target, replay with 0, 20, 40 and 60 ms of leading silence. Count each word once when testing success at all four starts. Resample the original speaker group or recording, never four independent copies.
- **Separate phoneme check.** Kendall and Farrington, [CORAAL](https://doi.org/10.7264/1ad5-6t35), DCA, PRV and ROC components. [MFA-aligned tiers](https://lingtools.uoregon.edu/coraal/aligned/) by Farrington and Kendall, June 2019. [Audio mirror](https://huggingface.co/datasets/zsayers/CORAAL/tree/9a6f0dad79d285bffdda30e18125bad6cc860ba5/wav). [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), private noncommercial evaluation only. Downmix and resample 12 source interviews, merge overlapping windows with at least eight seconds of history where available and two seconds following targets. Use all 41 exact targets on the supplied word and phone tiers. Rochester contributes 30, including 19 in one recording. Recalculate the same words with PocketSphinx first-sound boundaries. The two estimates agree within 40 ms on 39. No CORAAL speech, labels or features enter the E02 payload.
- **Separate context check.** Put published excerpts back in order within each of the 19 NaturalVoices recordings. Cap gaps at 240 ms, then round each next start up to the 80 ms grid. This preserves the audio samples and timing phase of the original target clips while allowing the detector to retain state through earlier speech. These compilations omit material absent from the release. They reuse the same 99 targets. Never pool them with isolated results or describe them as intact episodes.

The two supplementary checks were added after the first podcast results. They have no role in threshold selection. The number of independent groups is small. Paired intervals use 20,000 resamples of whole groups with replacement and a fixed seed. Draws without a target contribute to exposure measures only. Differences that appear consistent on the small samples may still disappear on the next show.

## Reproducibility

Use the [replay instructions](PHONE_REPLAY.md) to check the saved measurements, regrade the models or rebuild the dashboard without fitting anything.

[Protocol](EARLYBIRD_DISTILL_PROTOCOL.md) · [Test programs](../detection/student) · [Recreate the report](PHONE_REPLAY.md#rebuild-the-dashboard-from-saved-decisions) · [Playback parity](../podcasts/Tests/StudentEditCheck.swift)

Local inputs and results live under `artifacts/detection/student/`. The report is `phone.json`, the historical clocks are in `editor.json` and the additional speech results are under `fresh/`.

The dashboard exports aggregates only. Original downloads, checksums, source selections and private per-clip traces stay local for reproducibility. The E02 worker received numerical training arrays, model parameters and the training code. Its temporary upload volume and local CLI profile were removed. Feature arrays may preserve speech. Keep them private.
