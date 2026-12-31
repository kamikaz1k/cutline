# Cutline · learning from recorded podcasts

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

[Run this experiment](PODCAST.md) · [Original measurements](MATCHBOX_RESULTS.md) · [Fixed protocol](PODCAST_PROTOCOL.md) · [Recording overlap check](PODCAST_SPLIT_AUDIT.md)

Numbered notes give [local file paths](LOCAL_DEMOS.md#research-files) for the original research Mac.

**Verdict.** Fine-tuning on real recordings improved complete coverage from 4.1% to 28.7% on previously unseen podcast clips. At 500 ms the new detector identified and covered 269 of 938 words. False cuts fell from 3.19 to 1.55 per clean hour. **The filter still leaves much of the profanity audible.** A 750 ms buffer gained no extra words in the main preset. The main constraint is missed detections.

[Compare the six runs locally](PODCAST.md#follow-a-run) · [Build the research player](PODCAST.md#export-and-verify-the-iphone-build) · [Locate the listening files](#listen-to-the-example)

The original project and ZIP stay on the research Mac as `artifacts/matchbox/Cutline-Podcasts/Cutline.xcodeproj` and `artifacts/matchbox/Cutline-Podcasts.zip`. Both versions of the example contain explicit language.

The model is for local noncommercial research. The Mac can process streamed PCM and the included iPhone project processes audio files the user opens. System-wide interception and physical iPhone performance are outside these measurements.

## Unseen podcast test

The frozen comparison[^file-1] covers 938 marked words in 881 clips and 8,314 randomly selected clean clips totaling 10.345 hours. The table uses the same samples, sensitivity choices locked on development data, and a 500 ms playback delay. “Match” means a correct acoustic class and timing overlap. “Full” also requires covering the entire word before playback. The final column is the time removed from clean clips.

| Detector and mode | Match | Full | Full rate | False cuts | False/h | Clean audio cut |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original player | 79 | 38 | 4.1% | 33 | 3.19 | 16.09 s |
| Original, retuned | 114 | 60 | 6.4% | 37 | 3.58 | 18.01 s |
| **Podcast preview** | **333** | **269** | **28.7%** | **16** | **1.55** | **7.51 s** |
| Original quiet | 34 | 9 | 1.0% | 11 | 1.06 | 5.39 s |
| Original, retuned quiet | 36 | 14 | 1.5% | 11 | 1.06 | 5.44 s |
| Podcast quiet | 134 | 90 | 9.6% | 2 | 0.19 | 0.99 s |

Turning on **Reduce false alarms** avoided 14 false cuts here and cost 179 complete words. The 1,388 extra clips selected for similar sounds were harder. The new preview made 10 false cuts in 1.873 hours (5.34/h), compared with 13 (6.94/h) in the original and 15 (8.01/h) in the retuned original. The new quiet setting made three (1.60/h). These additional clips are excluded from the main rate.

The new preview covered 235 previously missed words while losing four the original player got right. Relative to the retuned original it gained 220 and lost 11. The 95% paired bootstrap intervals below use 10,000 resamples of the 136 known recording groups. Only 34 groups include positive clips. The intervals reflect uneven sampling across these groups. They omit uncertainty from the labelers, model selection and training seeds.

| Preview comparison | Coverage change, percentage points | 95% interval | False cuts/h change | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Podcast vs original player | +24.6 | +19.4 to +35.5 | −1.64 | −2.69 to −0.33 |
| Podcast vs retuned original | +22.3 | +17.3 to +32.3 | −2.03 | −3.20 to −0.57 |

The 95% interval for the podcast preview alone is 22.5–41.1% full coverage and 0.81–2.45 false cuts/h. The largest linked group contributes 250 words, of which 56 were completely covered. Excluding that group yields 31.0%. Giving each positive group equal weight yields 34.4%. The development result of 38.0% overstates the observed test rate by 9.3 percentage points.

### How much audio actually changed

| At 500 ms | Untouched words | Partly covered | Wholly covered by any mask | Target sound covered | Exposed audio | Extra audio removed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original player | 859 | 41 | 38 | 9.0% | 289.39 s | 30.25 s |
| Original, retuned | 824 | 54 | 60 | 12.8% | 277.26 s | 38.36 s |
| Podcast preview | 603 | 65 | 270 | 38.0% | 197.17 s | 73.07 s |
| Podcast quiet | 803 | 45 | 90 | 15.6% | 268.22 s | 24.53 s |

One of the 270 completely masked words lacked a matching trigger. That leaves 269 strict successes. Only 250 of the 881 positive clips met the strict test for every word. Counting any mask raises this to 251. The preview removed 120.67 of the 317.84 labeled target seconds. It also removed 73.07 seconds outside those labels, including 7.51 seconds on clean clips and 65.56 seconds elsewhere. Extra time includes adjacent speech, silence, other sounds and uncertainty around word edges. It increased as more words triggered the filter.

### What a longer queue buys

The detector saw the same stream in every row. More delay changes which samples are still replaceable. It does not change the event scores.

| Delay | Original full | Retuned full | Podcast full | Podcast coverage | Target audio covered | Podcast quiet full |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 250 ms | 0 | 0 | 0 | 0.0% | 18.3% | 0 |
| 350 ms | 0 | 1 | 19 | 2.0% | 28.7% | 0 |
| 400 ms | 2 | 10 | 66 | 7.0% | 33.3% | 8 |
| 450 ms | 17 | 44 | 212 | 22.6% | 36.6% | 55 |
| **500 ms** | **38** | **60** | **269** | **28.7%** | **38.0%** | **90** |
| 600 ms | 49 | 60 | 269 | 28.7% | 38.0% | 108 |
| 750 ms | 49 | 60 | 269 | 28.7% | 38.0% | 108 |

The first decision on a correctly matched word arrived a median of 440 ms after its labeled onset, with the 95th percentile at 580 ms. The timing analysis[^file-2] replays every trigger with unlimited buffering. Of 938 words, 605 had no matching detection. Another 64 were detected but the proposed intervals themselves left gaps. All 269 remaining words passed. Of the 197.17 seconds exposed, 192.03 seconds came from unmatched words. With these same preview predictions and mask sizing, increasing the queue alone could recover zero extra words. The quieter preset behaves differently. Eighteen matched words could be recovered with more delay, and 600 ms recovered all 18.

### Differences between words and recordings

The rows below use the literal English forms in the transcriptions. The train column is the number of occurrences in the newly added podcast training split, before augmentation. The two related spellings share one class at inference. Each occurrence can earn credit once.

| Word | Train | Test | Original full | Retuned full | Podcast matches | Podcast full | Full rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fucking | 2,619 | 317 | 20 | 32 | 183 | 144 | 45.4% |
| shit | 2,866 | 295 | 2 | 1 | 67 | 57 | 19.3% |
| fuck | 1,962 | 192 | 13 | 21 | 63 | 53 | 27.6% |
| damn | 390 | 78 | 3 | 6 | 13 | 10 | 12.8% |
| bitch | 328 | 45 | 0 | 0 | 4 | 3 | 6.7% |
| asshole | 103 | 11 | 0 | 0 | 3 | 2 | 18.2% |

Performance varies even between frequent classes. The rarest form has just 11 test occurrences. Avoid extrapolating those rates to a show or a speaker. On clips with more than one target the preview fully covered 25 of 106 words. It covered 265 of 894 recognizer-confirmed words and 4 of 44 disputed words. The clean clips paired with a positive recording produced 7 false cuts in 5.81 hours. Clips from control-only recordings produced 9 in 4.54 hours.

For 598 words in recognizer-confirmed clips, both aligners supplied matching spellings, valid times and CTC alignment scores of at least 0.50. With identical predictions the new preview got 205 full words (34.3%) against Qwen3 times and 235 (39.3%) against CTC times. The retuned original got 48 and 62. This sensitivity check uses a subset with better agreement. Manual review of word edges would help establish how much of the apparent leakage is audible.

## Which model runs on the phone

The six experiments fit different versions of one architecture, [NVIDIA MatchboxNet 3×1×64 v2](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/commandrecognition_en_matchboxnet3x1x64_v2/-). The detector keeps 73,344 parameters from the encoder and adds a 774-parameter frame classifier. Its 74,118 parameters are shared across six slightly different frequency and gain views of the same sound. The player runs a single selected model. It combines the six results, checks for a sustained detection, then replaces part of the buffered audio with a tone or silence. Only the detector needs Core ML.

An epoch is a pass over one run's training examples. A run trains one set of weights for several epochs. At the end of each run, the epoch with the best validation frame F1 is eligible. Only then does calibration compare confidence thresholds and required consecutive hits. Calibration changes the trigger rule without training any weights.

| Run | Starts from | What the comparison asks |
| --- | --- | --- |
| 1 · Control | NVIDIA encoder | How far do the new podcast word timings get us with the old character labels? |
| 2 · Warm start | Original Cutline | Can an existing detector adapt using a smaller learning rate, more examples of targets and the new character labels? |
| 3 · Full labels | NVIDIA encoder | What changes from run 1 when we add character labels to all 30,768 podcast training clips? |
| 4 · More context | NVIDIA encoder | Does listening 60 ms longer help enough to justify the smaller remaining buffer? This run also emphasizes positive examples. |
| 5 · Refined | Run 3 | Does continued training at a lower rate on more positive examples help? |
| 6 · Timing | Run 3 | Does an extra training term for early hits and false alarms improve run 5's recipe? |

Runs 5 and 6 are independent branches of run 3. Each uses the same initial weights and seed. The recognizers, aligners and extra training head stay on the Mac. A [separate runbook](PODCAST.md) details these comparisons and reproduction commands.

## What the Mac did

The M1 Max trained the model through PyTorch MPS with a 3,072 MiB Metal allocator limit. Each update uses up to 64 random crops with 256 output frames each, or 2.56 seconds of predictions plus acoustic context. Training combines weighted frame classification with an auxiliary character loss wherever character targets exist. It applies clipping to the gradients and uses AdamW with a cosine learning-rate schedule. The original 9,524 examples and 30,768 podcast clips supply 40,292 base inputs. The number of examples per epoch is higher because of augmentation.

For runs 5 and 6 the CPU prepared the common input features once while run 4 trained on the GPU. The shared directory contains 56,644 training and 2,878 development examples. Every one of the 38,190 character arrays matched its original. An independent sample of 128 re-extracted feature and label pairs matched exactly. The additional 7,653 augmented copies are stored last, so the same source can serve run 3 by dropping just those copies.

I measured two versions of the training loop on the same crops. The faster one prepares the next CPU input while the GPU finishes the previous step. After warming the data, I alternated four passes of 68 batches per recipe, excluding the first eight batches of each pass from timing. The step losses and final weights were identical for all passes within each recipe.

| GPU scheduling probe | Sequential batches/s | Overlapped batches/s | Change |
| --- | ---: | ---: | ---: |
| Refined[^file-3] | 20.08 | 25.26 | +25.8% |
| Timing[^file-4] | 19.84 | 20.97 | +5.7% |

Run 4 was also active during the probes. These short measurements include contention and cache effects. The extra timing loss adds work, and the smaller difference is within the range of run-to-run variation. A separate CPU check on 264 development clips across all five sources took 4.88–5.02 seconds with one worker, 1.75 with three and 1.38 with four. Their frame probabilities were bit-identical. The accelerated evaluation path preserves clip order, processes independent clips concurrently, and keeps long calls serial.

### Completed training runs

| Run | Epochs | Train batches | Elapsed | Mean epoch | Best epoch | Frame F1 | Metal MiB | RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 · Control | 24 | 18,384 | 18m 23s | 40.1s | 18 | 0.69369 | 2,130.3 | 591.5 |
| 2 · Warm start | 12 | 10,632 | 10m 57s | 41.7s | 9 | 0.69469 | 2,138.3 | 686.8 |
| 3 · Full labels | 24 | 18,384 | 16m 30s | 36.2s | 24 | 0.70522 | 2,130.3 | 720.7 |
| 4 · More context | 24 | 21,264 | 20m 35s | 44.6s | 21 | 0.71485 | 2,138.3 | 630.0 |
| 5 · Refined | 12 | 10,632 | 6m 05s | 29.6s | 9 | 0.71282 | 2,138.3 | 595.3 |
| 6 · Timing | 12 | 10,632 | 6m 27s | 31.5s | 9 | 0.71441 | 2,140.5 | 710.8 |

Across the six logs[^file-5] the trainer recorded 108 epochs, 89,928 optimizer steps and 4,860 validation batches. Run times include loading and validation. They exclude the initial data preparation and the separate sensitivity search. The combined trainer time was 78m 58s. Run 2 loaded 56,644 training examples in 155.9 seconds. Runs 5 and 6 reused those features in 8.47 and 8.01 seconds. Wall time also varied with other processes and CPU work. The Mac reported nominal thermal status during checks. Driver allocation and process RSS are separate peaks with overlapping unified memory.

Frame F1 measures whether the model finds positive frames on a 2,878-clip development subset. It treats the target classes as a single category. It can increase even when a full word is missed. Training loss also changes scale with the auxiliary tasks. The decision about which model to use comes from the comparison of whole words below.

## Which speech reached the experiment

A transcript search of the [NaturalVoices speech release](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h) found 11,069 occurrences of six exact English word forms in 790,267 utterances. Restricting the source IDs to those with a [CC BY audio tag](https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv) left 10,563 candidate words in 9,772 clips. Every candidate clip was acquired, along with 41,633 possible controls. All seven source hashes matched. Each selected waveform passed the format, duration and source-ID checks.

A separate [Parakeet recognizer](https://huggingface.co/mlx-community/parakeet-tdt-0.6b-v2) agreed on the full target spelling sequence for 9,267 of 9,772 positive clips (94.8%). The comparison used the words in order, including repetitions. Training retains only confirmed positives with plausible [Qwen3 alignment](https://huggingface.co/mlx-community/Qwen3-ForcedAligner-0.6B-8bit) times. Development and test keep disputed positives when a valid alignment is available. Test includes 44 such words. Control clips with contradictory, missing or related predictions were dropped.

An [independent overlap check](PODCAST_SPLIT_AUDIT.md) found 86 exact PCM duplicates. All 21 duplicate pairs spanning splits affected training and development. Both copies were removed from the manifests, along with 174 additional control clips in linked development groups. No selected podcast audio matched the PCM from the earlier 9,524 training entries. The complete audit[^file-6] gives the exclusions and manifests. All original selections remain in the offline cache.

| Retained podcast data | Train | Development | Test |
| --- | ---: | ---: | ---: |
| Total clips | 30,768 | 9,153 | 10,583 |
| Hours across all clips | 35.24 | 10.24 | 13.44 |
| Source IDs | 1,152 | 244 | 261 |
| Connected groups | 629 | 114 | 136 |
| Sources with targets | 980 | 92 | 107 |
| Positive clips | 7,653 | 699 | 881 |
| Target words | 8,268 | 764 | 938 |
| Words confirmed by the recognizer | 8,268 | 716 | 894 |
| Random control clips | 17,954 | 7,325 | 8,314 |
| Random control hours | 20.21 | 8.11 | 10.35 |
| Additional near-miss clips | 5,161 | 1,129 | 1,388 |
| Additional near-miss hours | 6.47 | 1.41 | 1.87 |

Known groups do not cross splits. [SPARC](https://huggingface.co/datasets/timtsapras23/SPARC) provides incomplete recording links. All test recordings have links, but repeated speakers or formats could still go undetected. The two most prolific test sources contribute 155 of the 938 target words. Confidence intervals resample known groups in pairs, preserving the same recordings for each comparison. The estimates are conditional on the automatic word labels.

The test deliberately contains many positive clips. Random controls include clean passages from the same sources and from sources with no transcript hits. The separate near-miss sample overrepresents similar sounds. Its false-alarm rate is reported separately. None of these samples can estimate how often a particular show actually contains profanity.

The decoded audio audit[^file-7] checked all 50,504 clips against their PCM hashes, lengths, channel count and 16 kHz sample rate. All were distinct. No clip was silent. A total of 965 clips reached the digital peak on at least one sample, including 107 in test. They stayed in the experiment. A single peak alone cannot establish audible distortion.

Two aligners placed the same 938 test words independently. Their median absolute difference was 40 ms at both edges. At the 90th percentile it was 100 ms. They disagreed by more than 200 ms on 21 starts and 15 ends. Qwen3's median signed offset was −20 ms at each edge relative to the CTC alignment. These differences matter when a few milliseconds of uncovered audio can turn a success into a miss. The second alignment is used to check how sensitive the result is to the chosen clock.

## What the clocks measure

The model reports a class every 10 ms. The live processor receives 20 ms blocks. For each trigger it accounts for right context, consecutive hits, the arrival of the block containing the final frame and a 10 ms scheduling reserve. The proposed mask starts up to 170 ms before the first hit and extends 160 ms past the active region. Later updates can lengthen the mask only on samples still in the queue.

A detection must have the correct acoustic class and overlap its reference. Each trigger matches at most one word. A complete success also requires every labeled millisecond to be covered by the union of available masks. The two related F-word forms share an acoustic class. A wrong-class bleep can obscure audio without earning a correct detection. False cuts count merged intervals per hour on entirely clean clips. Excess time includes all audio removed outside reference spans, including the padding around a correct word.

## What the partial runs established

Both early fine-tunes ran locally while the Mac continued fetching the source archives. They used the original development interviews, read speech and synthetic examples to compare settings. The original player covered 24 of 152 interview words at 500 ms and had 4.30 false cuts per clean hour across interviews and narration. A pilot with 1,888 extra real podcast words covered 30 at 3.44 cuts per hour. With the first complete archive it covered 37 at 5.45 cuts per hour. The two pilots used recalibrated settings. Reusing the original threshold unchanged covered only 3 and 2 words respectively. The early runs did not enter model selection or the podcast test.

On the final podcast development set, the first player's original preset covered 59 of 764 words with 2.22 false cuts per clean podcast hour. Recalibrating those same weights covered 84 at 2.71 cuts per hour. This comparison distinguishes changing the gate from retraining the acoustic model. Both the original and the podcast candidates use six simultaneous acoustic views.

## How the model was chosen

All rows below use the same 764 podcast development words, 8.11 hours of ordinary clean podcast clips and 6.97 hours of clean interviews and narration. Each preview setting met a limit of six false bleeps per hour on each clean pool. The selection score weights full coverage on podcasts at 65%, interviews at 20%, read speech at 10% and synthetic speech at 5%. The limits and weights are comparison choices. They do not establish an acceptable consumer experience.

| Development model | Threshold × hits | Podcast hits | Entire words | Coverage | False/h podcast | False/h other | Score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original, retuned | .998 × 3 | 161 | 84 | 11.0% | 2.71 | 5.88 | .1776 |
| 1 · Control | .980 × 5 | 290 | 229 | 30.0% | 1.11 | 4.44 | .3296 |
| 2 · Warm start | .975 × 8 | 290 | 197 | 25.8% | 1.73 | 4.44 | .3141 |
| 3 · Full labels | .980 × 5 | 305 | 234 | 30.6% | 0.99 | 5.59 | .3629 |
| 4 · More context | .990 × 3 | **362** | 221 | 28.9% | 3.45 | 3.15 | .3098 |
| 5 · Refined | .980 × 5 | 338 | 281 | 36.8% | 1.60 | 4.88 | .3938 |
| **6 · Timing** | **.975 × 5** | 344 | **290** | **38.0%** | **1.11** | **4.44** | **.3985** |
| 6 · Quiet | .990 × 8 | 170 | 102 | 13.4% | 0.12 | 0.86 | .1613 |

Runs 1 and 2 each matched 290 words. Run 1 covered 32 more of them in full, despite the lower frame F1. Adding the character targets in run 3 yielded five more full podcast words than run 1 at the same trigger settings. The larger change was on development interviews, where coverage went from 35 to 55 of 152. The longer-context model matched the most podcast words but left fewer fully covered.

Run 5 added 47 complete podcast words over run 3. Run 6 covered nine more than run 5 with four fewer false cuts on ordinary podcasts. That final difference is small and includes a change in the best trigger settings. The result comes from one seed per recipe. Establishing a reliable advantage for the extra training term would require repeated runs on independent data.

I froze the full selection record[^file-8] before evaluating any detector on the podcast test recordings. The winner was epoch 9 of `nv-timing.pt`. The Quiet setting had to be at least as strict on both threshold and hit count, and meet one false cut per clean hour on each development pool. The selected checkpoint[^file-9] stores both policies. Both use a 240 ms acoustic lookahead. A 25 ms analysis window and block rounding put the first pair of predictions at 280 ms. Five sustained frames allow a first trigger at 320 ms. With a 10 ms processing reserve, a 500 ms buffer leaves at most 170 ms for covering audio before that first qualifying frame.

The source checkpoint SHA-256 is `58471091a4c660be4bde14dd846ffcefc1fb296212647d3f8363e5125d5d0c86`. The selection record SHA-256 is `09534e88d14bac9bf88f3e460c62921b5cce383c7126bff031ec65b01b6c1849`.

## Transfer to other voices and formats

These older tests[^file-10] use the same clips as the first evaluation[^file-11]. All use a 500 ms delay. Some synthetic and read examples were seen in earlier exploratory evaluation, so these are secondary checks. The two false-cut columns are counts on the clean clips in each set. No hourly rate should be inferred from a minute or two of synthetic controls.

| Source | Targets | Original full | Podcast full | Quiet full | Clean hours | Original false | Podcast false | Quiet false |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kokoro synthetic | 142 | 87 | 105 | 67 | 0.070 | 0 | 0 | 0 |
| Qwen3-TTS expressive | 72 | 9 | 44 | 20 | 0.028 | 3 | 1 | 1 |
| Common Voice read speech | 137 | 42 | 39 | 18 | 0.856 | 1 | 1 | 0 |
| Santa Barbara conversation extracts | 90 | 0 | 9 | 2 | — | — | — | — |
| CORAAL DC interviews | 172 | 15 | 41 | 9 | 2.196 | 8 | 18 | 5 |
| LibriSpeech clean narration | — | — | — | — | 5.403 | 12 | 16 | 6 |
| DataHive calls | 16 | 0 | 0 | 0 | 3.355 | 6 | 2 | 0 |

Synthetic speech was much easier for this model. The new preview covered 73.9% of Kokoro words and 61.1% of expressive words, compared with 28.7% of real podcast words. DC interview coverage improved from 8.7% to 23.8%. False cuts there rose from 3.64/h to 8.20/h, above the six-per-hour limit applied to the **pooled development** sample. Clean narration also worsened from 2.22/h to 2.96/h. Read speech lost three full words. Combining these populations into a single success rate would obscure those differences.

The DC sample contains five recordings, with 109 of 172 words in one of them. Only 14 of 90 Santa Barbara labels had an alignment score of at least 0.5. The telephone test has 34 uninterrupted calls, but just 16 marked targets. The original [test notes](MATCHBOX_RESULTS.md#how-much-to-trust-these-numbers) describe the recruitment, alignment and independence limitations.

### Continuous audio

The Swift stream[^file-12] ran without interruption within each call. A sample-by-sample comparison covered all 274,851,505 input samples (4.77 hours). The new player made four cuts totaling 2.06 seconds. Two fell on the 22 entirely clean calls (3.355 hours, 0.60 per hour). **No cut overlapped any of the 7.198 seconds labeled as target speech.** The original changed 3.10 seconds over seven cuts and also failed on every marked word. This test preserves long stretches of background sound, level changes and conversations that isolated clips do not capture.

Original native counts[^file-13] · New native counts[^file-14]

## Core ML and iPhone checks

The player[^file-15] includes a Swift frontend, the Core ML detector and the synthetic example. The first player remains separate. The new bundle ID is `local.research.CutlinePodcasts`. The packaged training checkpoint SHA-256 is `c76339c4878a665949464d997666dd7e1a2251b953c682cc61831de4d316b0ba`. Its metadata includes the two frozen trigger rules.

| Check | Evidence |
| --- | --- |
| Size before compilation | 185,183 bytes for the Core ML package including 148,672 bytes of weights. The frontend matrices use 412,736 bytes. Together they take 597,919 bytes, excluding the app, demo and runtime memory. |
| Model conversion | Core ML Tools warned that this version was tested through PyTorch 2.7.0. The training environment used 2.8.0. On the example, all 2,356 frame winners matched the reference on both Mac compute settings. Maximum absolute score differences were 0.00448 with the Neural Engine permitted and 0.00424 with CPU only. |
| Compute plan | The Mac plan[^file-16] preferred the Neural Engine for 49 operations and CPU for two. CPU-only selected CPU for all 51. [Preferred placement](https://developer.apple.com/documentation/coreml/mlcomputeplandeviceusage) does not prove actual execution. |
| Buffered output | The stream returned audio before the end of input. All 376,880 mono samples agreed with the expected masks at 150, 250, 500 and 750 ms for mute, and at 500 ms for a beep. For 48 kHz stereo, 66,240 frames were muted on both channels and 1,064,400 were unchanged. Verification record[^file-17] |
| iOS | Release builds for the simulator and unsigned iPhone target succeeded. The iPhone 17 Pro simulator[^file-18] running iOS 26.5 opened the app and showed 1,178 steps of 20 ms and two cuts at the default 500 ms setting. The simulator used CPU. No physical iPhone was profiled. |

### Paired Mac replay

The native replay[^file-19] processed all 10,583 clips in the earlier coverage study. Its 9,195 primary outputs paired with the reference. The masks were identical on 9,190. Five changed slightly, with no gain or loss of a matched word or a fully covered word. Both implementations matched 333 of 938 and covered 269 completely. Core ML made 16 false cuts on ordinary controls and 10 on the separate 1,388 similar-sounding controls. Of 2,419,183 updates, 418 exceeded the 10 ms compute reserve. This was a replay on the Mac.

The additional 1,868 recordings[^file-20] returned the same full counts as the earlier Podcast reference in all five sets, including 41 of 172 interview targets and 39 of 137 read targets. This check ran while a different model was being trained. It verifies output agreement and does not isolate throughput.

The subsequent [detection comparison](DETECTION_RESULTS.md) restored clips with disputed transcripts and invalid timing. It counts whether the detector found the word, independently of mask coverage. Its headline numbers use different denominators.

### Listen to the example

Both WAVs and the edit intervals stay on the research Mac under `artifacts/matchbox/`. The original is `Cutline-Podcasts/Assets/Example.wav`. The filtered audio and exact intervals are `naturalvoices/native/Filtered.wav` and `naturalvoices/native/Filtered.json`.

**Both tracks contain explicit language.** The 23.555-second example reuses eight prompts from the two synthetic tests. The default player cuts at 8.52–9.33 s and 18.13–18.72 s. Three other marked words starting around 1.28, 5.66 and 15.64 s are missed. At 250 ms, the first cut starts about 150 ms into the word. At 500 ms it covers the entire reference. Switching from 500 to 750 ms leaves the same two masks. A correct timing calculation cannot fix the other three misses.

### What the offline recognizer still heard

I ran Parakeet on the original 881 timed positive clips and the same clips after the Swift beep filter, using both the initial weights and the podcast fine-tune. The recognizer found **905 of 938** reference sound classes before filtering. After the initial filter it still found 826. After the fine-tune it found **573**. That means the initial filter removed 79 originally recognized occurrences and the fine-tune removed 332. The paired check[^file-21] compares class counts within clips. The synthetic example[^file-22] went from five recognized to three with the fine-tune. A missing transcription does not establish what a person would understand.

### Playback scheduling

In a one-minute paced Mac check[^file-23], the fine-tuned native filter returned all 3,000 output blocks plus its 8,000-sample tail. Startup and priming took 294 ms. Round trips took 2.20 ms at median, 4.95 ms at P95, 6.64 ms at P99 and 13.48 ms at worst. Three exceeded the 10 ms processing reserve. None exceeded the 20 ms period once sent, but one exceeded 20 ms from its scheduled send time. This measured a local process pipe. A physical phone's audio route and scheduling remain untested.

[^file-1]: Research Mac · `artifacts/matchbox/naturalvoices/evaluation/results.json`
[^file-2]: Research Mac · `artifacts/matchbox/naturalvoices/evaluation/timing-breakdown.json`
[^file-3]: Research Mac · `artifacts/matchbox/naturalvoices/warm-speed-refine.json`
[^file-4]: Research Mac · `artifacts/matchbox/naturalvoices/warm-speed-timing.json`
[^file-5]: Research Mac · `artifacts/matchbox/naturalvoices/progress`
[^file-6]: Research Mac · `artifacts/matchbox/podcast/audit.json`
[^file-7]: Research Mac · `artifacts/matchbox/podcast/quality.json`
[^file-8]: Research Mac · `artifacts/matchbox/naturalvoices/validation/selection.json`
[^file-9]: Research Mac · `models/matchbox/podcast-detector.pt`
[^file-10]: Research Mac · `artifacts/matchbox/naturalvoices/legacy-test/results.json`
[^file-11]: Research Mac · `artifacts/matchbox/frozen/results.json`
[^file-12]: Research Mac · `artifacts/matchbox/Cutline-Podcasts/Shared/Detector.swift`
[^file-13]: Research Mac · `artifacts/matchbox/native/live-calls.json`
[^file-14]: Research Mac · `artifacts/matchbox/naturalvoices/native/live-calls.json`
[^file-15]: Research Mac · `artifacts/matchbox/Cutline-Podcasts/README.md`
[^file-16]: Research Mac · `artifacts/matchbox/naturalvoices/native/ane-plan.json`
[^file-17]: Research Mac · `artifacts/matchbox/naturalvoices/native/verification.json`
[^file-18]: Research Mac · `artifacts/matchbox/naturalvoices/native/simulator.png`
[^file-19]: Research Mac · `artifacts/matchbox/naturalvoices/native/podcasts.json`
[^file-20]: Research Mac · `artifacts/matchbox/naturalvoices/native/previous-sets.json`
[^file-21]: Research Mac · `artifacts/matchbox/naturalvoices/native/listen.json`
[^file-22]: Research Mac · `artifacts/matchbox/naturalvoices/native/demo-listen.json`
[^file-23]: Research Mac · `artifacts/matchbox/naturalvoices/native/paced.json`
