# E18 · Telegram TinyASR for Cutline

[Experiment plan and replay commands](TINYASR_PROTOCOL.md) · [Aggregate results](tinyasr-comparison.csv) · [Research priorities](RESEARCH_IDEAS.md) · [Build 12 player comparison](PODCAST_PLAYBACK.md)

**Build 12 now uses one `en-ru-uk` pack with a 3 s preview for podcasts.** [The Swift player](PODCAST_PLAYBACK.md) covered 105 of 116 marked words with the first sound allowed and touched 4 of 120 clean clips. The earlier 103/116 below used a narrower vocabulary and required a matching word class. We kept 320 ms of padding at each end. The shorter edit saved over a minute on the clip benchmark but missed more endings in uninterrupted speech.

**Keep the current live settings.** No tested TinyASR rule met the existing clean-speech limits at 100, 250 or 500 ms. The E18 research runs below used unchanged INT4 weights and at most two background CPU decoders on the Mac. The [iPhone trial](../podcasts/README.md#build-12-with-tinyasr) followed these Mac experiments.

**Reading the scores.** A covered word must be muted from the end of its opening sound through its end. A word without that alignment must be muted in full. A higher covered count and fewer clean alerts are better. A completed scan can read the full future. A live result cannot.

## Completed scans on 938 test words

These are 10,610 clips from the existing benchmark. It includes 8,326 ordinary clips and 1,390 soundalikes. Thirteen positive clips without usable word times were decoded and excluded from scoring. The test split was held back from TinyASR selection. Previous Cutline projects have already measured other models on it.

| Method | Covered | Whole | Ordinary | Soundalikes | Time on controls | Surrounding audio | Mac scan |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Nemotron, 500 ms | 755 | 732 | 26 | 13 | 25.50 s | 356.00 s | Archived |
| en-fa | 751 | 739 | 8 | 2 | 6.94 s | 343.46 s | 37.58× |
| en-fa with Nemotron for S-word misses | 780 | 767 | 23 | 9 | 22.48 s | 365.22 s | Two engines |
| en-ru-uk | 846 | 829 | 6 | 1 | 4.98 s | 462.42 s | 30.97× |
| **en-ru-uk, shorter edit** | **844** | **827** | **6** | **1** | **4.82 s** | **391.00 s** | **30.97×** |
| Accept either pack | 861 | 844 | 10 | 2 | 8.12 s | 471.10 s | 16.98× |
| Accept either, shorter edit | 859 | 842 | 10 | 2 | 7.96 s | 399.40 s | 16.98× |
| Require both packs to agree | 731 | 717 | 4 | 1 | 3.96 s | 398.88 s | 16.98× |

The default comparison uses six benchmark spellings, with 320 ms before and after an estimated TinyASR word. Accepting either pack uses en-ru-uk's timing on agreement. The shorter edit was frozen separately. Scan speed divides the duration of all clips by measured decoding and target extraction time on the M1 Max. It excludes loading and file reads. Pair speed uses the sum of both passes on one worker. Replayed Nemotron outputs carry no new inference timing.

**The single-pack tradeoff.** The shorter en-ru-uk edit recovered 135 words missed by the current player and lost 46 it had covered, a net gain of 89. That moves coverage from 80.5% to 90.0%. The paired 95% interval for the gain was +5.14 to +13.95 percentage points, resampling 34 speaker groups 10,000 times. The 35 extra seconds of surrounding audio are spread over more catches. Total surrounding time per covered word was 463 ms versus 472 ms. This ratio includes all target-clip edits and cannot measure perceived listening quality.

The primary en-ru-uk result gained 30 words across the two F-word forms, 10 on the S-word, 17 on the B-word, five on the A-word and 29 on “damn.” The A-word sample contained only 11 words. The new model introduced four alerts on previously quiet ordinary clips while avoiding alerts on 24 others. It added no new soundalike clips. Lower totals cannot guarantee that every listener benefits.

**The second pack.** With shorter edits, adding en-fa gained 15 catches, cost five additional clean alerts and increased unpacked model files from 40.46 to 75.08 MB. The 95% interval for the pair versus Original was +6.69 to +15.76 percentage points. The smaller en-fa plus Nemotron hybrid had an interval of −0.34 to +6.19 points. The hybrid's observed gain is less certain.

**Sensitivity checks.** The initial 320 / 360 ms edit covered 853 words with en-ru-uk and 868 with either pack. It removed 489.92 and 499.04 seconds of surrounding audio. With the app's broader word list and fixed 320 / 320 ms edits, the same two configurations covered 851 and 864 with 7 / 1 and 12 / 2 clean alerts. The broader spellings include words outside the benchmark. The single pack's unmatched alerts on target clips rose from three to 22. Some may be genuine words without matching annotations.

### What listeners would hear

These counts use the union of all actual cuts on each test clip, including any triggered by a neighboring word. They estimate audible duration from alignments. They cannot tell whether a listener can understand a surviving fragment.

| Edit | Completely untouched words | Words leaking at least 100 ms after the first sound | Time audible after the first sound |
| --- | ---: | ---: | ---: |
| Original Nemotron, 500 ms | 100 | 136 | 31.39 s |
| en-fa | 181 | 161 | 39.15 s |
| en-ru-uk | 76 | 67 | 14.49 s |
| en-ru-uk, shorter edit | 77 | 69 | 14.73 s |
| Either pack, shorter edit | 62 | 56 | 11.76 s |
| Original, 1 s before and 240 ms after | 57 | 59 | 12.31 s |

This changes how to read en-fa's near-tie with Original. It covered almost as many full intervals, but left 81 more words completely untouched. At the other extreme, a one-second Nemotron lookback left the fewest words untouched among these options and removed the most surrounding audio.

## Is the advantage better recognition or better editing?

An additional check after the primary test found **877 matching alerts for Original** and **861 for en-ru-uk**. Of these, the standard edits failed to cover 122 and 15 respectively. The apparent advantage comes largely from placing the mute. Original is matched by time of detection, TinyASR by estimated word start. These counts cannot be read as a comparison of transcription error rates.

| Additional check | Covered | Whole | Surrounding audio | Time on controls |
| --- | ---: | ---: | ---: | ---: |
| Original, 740 ms fixed cut, best position on development | 762 | 732 | 356.60 s | 25.56 s |
| en-ru-uk, 740 ms fixed cut, best position on development | 833 | 773 | 325.70 s | 4.58 s |
| Either TinyASR, same fixed duration | 848 | 786 | 333.30 s | 7.42 s |
| Original, 750 ms before alert and 240 ms after | 823 | 798 | 545.06 s | 34.07 s |
| Original, 1 s before and 240 ms after | 853 | 847 | 733.16 s | 42.04 s |
| Original, 2 s before and 240 ms after | 862 | 862 | 1,383.58 s | 67.30 s |

Each 740 ms cut used the best position for that detector on development, starting 520 ms before a Nemotron alert or 260 ms before a TinyASR timestamp. Longer edits kept the same detection counts. An extra half second of lookback for Nemotron restored many words but more than doubled the surrounding audio removed relative to the current app.

## Does it hold up on other podcasts?

The [additional podcast sample](PHONE_VALIDATION.md) has no duplicate waveforms with development or test. Keep its two target groups separate. Sixteen of the 22 independent words come from one podcast group, so a difference of one word is weak evidence. The 77 exploratory words are from different recordings but may share speakers with earlier material. The controls comprise 4,920 ordinary and 840 soundalike clips.

| Completed scan | Independent / 22 | Exploratory / 77 | Ordinary | Soundalikes | Removed on controls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Nemotron | 20 | 64 | 11 | 11 | 14.78 s |
| en-ru-uk, shorter edit | 19 | 70 | 2 | 1 | 2.34 s |
| Either pack, shorter edit | 20 | 71 | 2 | 2 | 2.92 s |
| en-ru-uk, shorter edit and app vocabulary | 21 | 70 | 4 | 1 | 3.86 s |
| Either pack, shorter edit and app vocabulary | 21 | 71 | 4 | 2 | 4.44 s |

The clearest result here is fewer interruptions on clean clips. The larger gain in coverage on the 938-word benchmark did not repeat consistently on independent voices. The [app's 37 spellings](../podcasts/App/WordCheck.swift) recovered two more independent words than the six benchmark spellings for the single pack. Both came from alternate single-word forms. The same app setting with the shorter edit covered 849 of 938 on the original test with seven ordinary and one soundalike alert. It left 72 words completely audible and 14.07 seconds audible beyond the opening sound.

### Uninterrupted conversations

Sixteen [Open Yap conversations](PHONE_VALIDATION.md) contain 8.92 hours of speech from four speaker pairs. The transcript marks only 22 target words, 13 of them in one conversation. Counts of **unmatched alerts** include possible unmarked profanity and duplicate detections. An **unmarked cut** is a merged interruption entirely outside the marked words. Neither is a verified count of false positives.

| Method | Covered / 22 | Whole | Unmatched alerts | Unmarked cuts | Time removed outside marks |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original Nemotron, 500 ms app mask | 11 | 10 | 56 | 54 | 45.55 s |
| Native en-ru-uk, downloaded | 13 | 13 | 2 | 2 | 8.24 s |
| Native either pack, completed | 14 | 13 | 2 | 2 | 8.37 s |
| en-ru-uk, 3 s preview | 14 | 13 | 5 | 4 | 11.57 s |
| en-ru-uk, 3 s preview and shorter edit | 11 | 10 | 5 | 4 | 9.62 s |
| Either pack, 3 s preview | 14 | 13 | 7 | 6 | 12.29 s |

The single pack's completed scan ran at 24.82× playback speed including file reads. Replaying arrival times with a fully available WAV preserved all of its cuts with zero startup wait, even after adding the measured model load. When limited to three seconds of future speech the native pass covered **zero** words. Overlapping windows brought that to 14. With the app vocabulary the latter retained 14 and added one unmatched alert.

Replacing 20 of the 22 word alignments with a second estimate reduced native single-pack coverage from 13 to 12 and overlapping-window coverage from 14 to 13. Both shorter versions covered 11 using either alignment. Given the sparse labels and small number of speaker pairs, the reduction in extra cuts is more convincing than the difference of a few words.

## When playback starts before scanning finishes

The 19-minute listening mix contains 116 marked words and 120 clean clips. It joins real excerpts from the existing test. The recognizer never resets at their boundaries. It is useful for comparing scheduling, but it overlaps the main benchmark and cannot supply independent evidence. Each TinyASR row here uses the fixed 320 / 320 ms edit.

| Schedule and available future audio | Covered | Whole | Clean clips touched | Time removed on those clips |
| --- | ---: | ---: | ---: | ---: |
| Original Nemotron, saved 500 ms app mask | 88 | 82 | 9 | 3.42 s |
| Native en-ru-uk, completed | 99 | 94 | 6 | 0.42 s |
| Native either pack, completed | 104 | 99 | 6 | 0.42 s |
| 2.56 s windows, 2 s preview, en-ru-uk | 94 | 90 | 6 | 0.58 s |
| 2.56 s windows, 2 s preview, either | 102 | 100 | 5 | 0.48 s |
| 4.8 s windows, 3 s preview, en-ru-uk | 103 | 100 | 4 | 0.50 s |
| 4.8 s windows, 3 s preview, either | 107 | 104 | 4 | 0.42 s |

**Downloaded file.** The single en-ru-uk native scan finished in 48.87 seconds. Replaying the measured delivery times against the local WAV preserved all 99 catches when playback started immediately, including a replay that added the measured 164 ms model load. This recording leaves a few seconds before the first marked word. A seek into speech or a slow download can change that result.

**Streaming a podcast.** Giving that same file decoder only three seconds of future samples covered just two words. It can wait for a sentence to finish. Repeatedly finalizing 4.8 seconds of recent audio every 1.6 seconds raised coverage to 103. With only two seconds available that schedule fell to 51, while a shorter scan every 640 ms covered 94. Running the 1.6-second window every 160 ms reached 52 at a 500 ms preview. A player should choose a schedule based on how much audio is actually available.

The two-pack bounded results merge independently measured clocks. The first delivered hit wins. Completed-file results instead prefer en-ru-uk's time on agreement. Their scores can differ even after both clocks have enough lead. A clean clip can be touched for a few milliseconds by a neighboring cut. That differs from counting detector alerts on isolated controls. The Original mix reference uses the saved signals on the current precomputed app clock, which differs from earlier real-time listening reports.

### Jumping straight to a word

The seek check replayed a jump to each of the 116 marked words and a second jump one second earlier. The model was already loaded, the complete waveform was in memory and no prior edits were available. These deliberately difficult starts measure how the first word fares when a scan has to start over.

| Seek at the marked word | No wait | 100 ms wait | 250 ms wait | 500 ms wait | 1 s wait | 2 s wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Start the native file decoder | 5 | 7 | 9 | 34 | 87 | 91 |
| Decode one 4.8 s window first | 11 | 63 | 99 | 101 | 101 | 101 |

The second approach reads the previous 1.6 s and the next 3.2 s. Processing took 154 ms at the median and 222 ms at the 95th percentile on this Mac, before the 20 ms playback reserve. No resulting cut touched the first second within any of 120 midpoint jumps into clean clips. With the jump one second before a marked word, the short window covered 101 versus 90 with the native scanner at zero wait.

**Design proposed before the phone trial.** Reuse edits at a position already scanned. At a new seek point, decode that first window as soon as 3.2 seconds of future audio are available. Continue scanning beyond it in the background. Check that the edit is ready before releasing the playhead. The observed 250 ms wait is a starting point for the phone test. It is not a latency guarantee.

## Live speech at 100, 250 and 500 ms

**No TinyASR rule passed both alert limits.** The clean-speech check stopped when every rule was already disqualified. The table covers all 764 development words. TinyASR alert counts are lower bounds after 5,429 of 7,348 ordinary clips and all 1,131 soundalikes. They cannot decrease. Another 1,919 ordinary clips were unnecessary for the decision. These results do not include a held-out live TinyASR run.

| Development rule | 100 ms | 250 ms | 500 ms | Ordinary alerts so far | Soundalike alerts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nemotron reference | 138 | 528 | 630 | 14 / 16 / 20 limits | 2 / 6 / 9 limits |
| First appearance | 280 | 595 | 677 | 234 | 98 |
| Minimum token score 0.40 | 260 | 591 | 677 | 94 | 51 |
| Minimum token score 0.70 | 161 | 507 | 652 | 25 | 14 |
| Immediate at 0.70, otherwise confirm | 186 | 534 | 669 | 46 | 24 |
| Immediate at 0.95, otherwise confirm | 130 | 465 | 651 | 34 | 16 |
| Confirm twice | 119 | 441 | 637 | 34 | 16 |
| Confirm twice at 0.40 or higher | 99 | 436 | **637** | **21** | **9** |

Rechecking 1.28 seconds of history every 80 ms lets the model react quickly. Requiring confirmation filters out many guesses, at the cost of another update. The strictest rule gained seven catches over Original at 500 ms and lost 39 and 92 against Tuned at 100 and 250 ms. It recovered 80 words from Original's misses at 500 ms, but lost 73 that Original caught.

These are measurements of a particular pipeline. The TinyASR clock charges elapsed computation and backlog on one background Mac CPU worker. The archived references use the original timing assumptions for each Nemotron configuration. On the separate 137-word development screen, replacing measured TinyASR service time with a hypothetical 8 ms raised the strict rule from 16 / 84 / 110 to 29 / 91 / 112. Faster hardware can help early decisions, but it does not remove false alerts. The [protocol](TINYASR_PROTOCOL.md) lists the stock and modified streaming trials.

## How much time does parallel scanning save?

We timed both packs on the same 19 min 17 s mix, first in sequence and then with one CPU worker per pack. Each row reports the time to finish **both** passes. All eight decodes reproduced the saved detections, word times and input positions. Elapsed delivery times vary with load.

| Two packs on the M1 Max | Sequential | Parallel | Speedup | Audio seconds per second in parallel |
| --- | ---: | ---: | ---: | ---: |
| Downloaded file, native decoder | 73.13 s | 49.11 s | 1.49× | 23.57 |
| 4.8 s windows every 1.6 s | 204.25 s | 115.47 s | 1.77× | 10.02 |

This was one timing run with the models already loaded. Another low-priority job ran during the sequential measurement. Both workers were available for the parallel measurement. Treat these as observed Mac timings. Phone latency, memory use and battery cost are still unknown.

**Use parallelism for research first.** A second pack covered 15 more words in the completed clip test, triggered five more clean alerts and added no coverage on the uninterrupted conversations with three seconds of preview. The phone trial used one pack.

The [experiment runner](TINYASR_PROTOCOL.md#running-several-experiments) assigns different packs or settings to separate workers. With one setting it splits independent clips across workers and saves every 16 clips. Keep each uninterrupted stream on one decoder per setting. Reuse the resulting timestamps to score all three delays and different decision rules without decoding again.

## How to read this comparison

A word counts when the correct class triggers an edit covering everything after the opening sound through the word's end. Without an opening-sound alignment the entire word must be covered. **Whole** uses the stricter rule for every word. **Ordinary** and **soundalike** count alerts on separate sets of clean clips before merging cuts. Both totals must stay within the current reference. **Surrounding audio** is the time removed outside the marked words in target clips. Some of that time can be silence.

The same saved sample can answer three different questions.

- **Live audio** has a fixed delay. At 250 ms, a decision can reach back at most 250 ms, including computation and a playback reserve. A word timestamp in the past cannot recover audio that has already played.
- **Bounded podcast preview** has a fixed amount of future audio. Feed full recordings at playback speed. The player can cut only samples that remain available when each result arrives.
- **Downloaded podcasts** can be read as fast as the decoder runs. A 500 ms startup wait can buy many seconds of future speech. A completed scan removes every timing constraint except placing the edit correctly.

Nemotron's 500 ms reference therefore has two scores on the 938-word test. Its live simulation covers 741 words. Its prerecorded player mask starts 500 ms before the recorded detection and covers 755. The latter is the comparison for completed TinyASR scans.

## Why Telegram's model is interesting

[Telegram's release](https://huggingface.co/TelegramMessenger/TinyASR) includes four INT4 Zipformer packs that understand English. The [native Rust decoder](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) runs on a CPU and exposes word intervals. It recognizes speech. Cutline maps words to the existing five sound classes and chooses edits. The decoder can [wait for sentence boundaries](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src/file.rs) and [adjust word times for model delay](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src/text.rs). This makes time of delivery as important as the word interval.

The first screen kept the two packs that covered 68 of 72 words when allowed to finish. The English–Persian pack (`en-fa`) needs 36.82 MB unpacked with the speech activity detector. The English–Russian–Ukrainian pack (`en-ru-uk`) needs 40.46 MB, about one tenth of the [398.7 MB Original Nemotron weights](PHONE_VALIDATION.md). The pair shares the activity detector and needs 75.08 MB. These are decimal file sizes. Working memory and device power require separate measurements.

## What the development split showed

On 764 target words, Original Nemotron and en-fa each covered 637. They each caught 82 that the other missed. En-ru-uk covered 681. Using either TinyASR pack covered 702, with 12 ordinary and two soundalike alerts against 20 and nine from Original. The two-pack approach removed 366.47 seconds of surrounding audio against 266.15 for Original. That prompted the shorter edit test.

The fixed edit starts 320 ms before the estimated word and ends 320 ms after it. A separate development-only rule caps extra time after long predictions. It stops adding time at 520 ms from predicted onset for en-ru-uk and the pair, or 440 ms for en-fa. It always preserves the recognized word. For the pair this saved 45.44 seconds of surrounding audio and lost five catches. Neither rule changed after the test started.

A separate hybrid used en-fa as primary. On development, adding every available Nemotron miss recovery reached 719 but exceeded the ordinary alert limit. Adding only the S-word class reached 668 and stayed within both limits. The hybrid uses archived original decisions. Running that option in an app would require both systems.
