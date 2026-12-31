# Cutline · what the first local build can do

> **Earlier experiment.** See [Build 12 playback results](PODCAST_PLAYBACK.md) for the current TinyASR recommendation. The settings below belong to this study.

**Research build, December 26, 2026 on a Mac with M1 Max and 32 GB memory.** [Run the player or replay a file](MATCHBOX.md) · [Locate the original and filtered examples](MATCHBOX.md#listen-and-test)

Numbered notes give [local file paths](LOCAL_DEMOS.md#research-files) for the original research Mac.

The simulator screen capture is local to the research Mac at `artifacts/matchbox/studio-preview.png`.

**Both versions contain explicit speech.** At the default half-second delay the filter fully covered only 15 of 172 labeled words in five held-out interviews. It made eight cuts in interview segments labeled clean. Faster hardware would leave most misses untouched. The model usually failed to recognize the word at all.

The small model can be trained locally, converted to Core ML and connected to a bounded audio queue. The iPhone player lets you compare two tracks of a local file. It computes replacements before playback using streaming deadlines. The Mac command-line tool also filters live PCM before the sender closes the input. No system sound or audio from other apps is intercepted. No audio went to a hosted service.

## What came through

The first table uses the fixed PyTorch checkpoint and its preview preset. “Detected” requires a one-to-one match with the correct acoustic class and an overlapping time interval. “Fully covered” also requires every labeled millisecond to be replaced. A partial bleep is a failure. The two related F-word forms share a class. A particular word may remain intelligible even when a machine-generated label is covered.

| Source | Target words | Detected | Fully covered at 250 ms | At 500 ms | At 750 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kokoro synthetic speech | 142 | 96 | 0 | 87 (61.3%) | 89 |
| Qwen3-TTS expressive speech | 72 | 34 | 0 | 9 (12.5%) | 27 |
| Common Voice read speech | 137 | 51 | 0 | 42 (30.7%) | 47 |
| Santa Barbara conversation excerpts | 90 | 1 | 0 | 0 | 0 |
| CORAAL, Washington DC interviews | 172 | 22 | 0 | 15 (8.7%) | 18 |
| DataHive, 34 complete conversations | 16 | 0 | 0 | 0 | 0 |

The final Swift / Core ML replay at 500 ms produced the same detection, full-coverage and clean-cut counts as PyTorch on the first five rows. This comparison includes all 1,868 clips in those sets. Native replay totals[^file-1] and Python results for all delays and both presets[^file-2] include denominators. The original model, threshold and hit count stayed fixed during the conversion check.

**Uninterrupted calls.** A second test sent 4.77 hours of calls through the Swift PCM pipe in 20 ms blocks, with one model session per call. It ran faster than real time. The comparison of actual waveforms[^file-3] accounted for all 274,851,505 samples. The filter changed 3.10 seconds across seven intervals. None overlapped the 7.198 seconds labeled as targets. The 16 labels agree with the supplier’s transcripts and are within the corresponding turns. Label quality still needs listener review.

**Why more delay helps only sometimes.** Of the 22 matched DC words, 7 were recognized too late to replace the beginning at 500 ms. The median budget needed for the matched words was 471 ms and the 95th percentile was 549 ms, including the 10 ms compute reserve. Extending playback to 750 ms recovered three full words. The other 150 targets were never matched. Across all 172 targets, 40.9 of 47.8 labeled seconds remained audible at 500 ms. The masks also removed 10.2 seconds outside labeled intervals, including lead-in, tail and false alarms.

**What to listen for.** In the 23.555-second example, the bleep at 1.17 s fully covers the first reference. A word at about 5.66 s gets through. The cut at 8.65 s begins about 40 ms late. Another at 15.64 s is missed, and the final cut near 18.17 s covers its target. The clip mixes eight synthetic prompts from the two test sets. Its five words are already represented in the table.

## What happened to clean speech

Count merged replacement intervals on completely target-free clips or calls, divided by the duration of those clips or calls. This excludes extra cuts inside positive recordings. For example, DC had 33 triggers and 22 correct matches overall. Only 8 of the extra triggers caused cuts on clips labeled clean.

| Source | Clean hours | Preview cuts | Preview cuts/hour | Reduce false alarms · cuts |
| --- | ---: | ---: | ---: | ---: |
| Read speech | 0.856 | 1 | 1.17 | 0 |
| DC interviews | 2.196 | 8 | 3.64 | 0 |
| LibriSpeech test-clean | 5.403 | 12 | 2.22 | 4 |
| Complete calls | 3.355 | 6 | 1.79 | 2 |

The stricter preset covered **1 of 172** DC words and **21 of 137** read words. Zero false alarms in a small sample cannot establish a zero error rate. The synthetic tests had 0 clean cuts in 252 seconds of Kokoro and 3 in 100 seconds of Qwen prompts selected to sound similar to the target words. These short challenges are unsuitable for estimating an hourly rate.

## What was tested on Apple hardware

| Check | Measurement |
| --- | --- |
| Training | 73,344 pretrained MatchboxNet parameters, 774 new output parameters. The selected run took 336.6 seconds including feature loading, with 24 epochs on the Mac GPU. Epoch 23 had the best development frame F1. |
| Data preparation | A separate speech model labeled 7,422 training clips in 1,188 seconds on the CPU. Generation, data downloads, alignment and other runs are additional. No GPU rental was used. |
| Deployment | Core ML package 185,011 bytes including 148,672 bytes in the weights file. The frontend uses another 412,736 bytes. Together these files occupy 0.60 MB before compilation. This excludes the player, example, runtime and activation memory. |
| Mac Core ML plan | 49 operations preferred the Neural Engine and 2 preferred CPU. The CPU-only plan preferred CPU for all 51. [Apple documents these as preferred devices](https://developer.apple.com/documentation/coreml/mlcomputeplandeviceusage). Actual utilization needs a separate measurement. |
| Unpaced file | 1,178 updates of 20 ms each. Warmed 95th percentile 0.432 ms with CPU and Neural Engine allowed, 0.334 ms with CPU only. The CPU option was faster on this short Mac run. |
| Paced stream | 3,000 blocks in one minute, 500 ms of queued audio. Round trip 2.20 ms median, 4.95 ms at the 95th percentile, 7.27 ms at the 99th, 33.79 ms worst. Ten round trips exceeded 10 ms and three exceeded 20 ms. |
| Output checks | All 376,880 mono samples agreed with the expected mute intervals at 150, 250, 500 and 750 ms. Bleep also passed at 500 ms. A separate 48 kHz stereo check passed with 1,052,880 unmasked frames unchanged and 77,760 frames silenced on both channels. |
| iOS | Release builds for simulator and unsigned iOS succeeded. The app launched in an isolated iPhone 17 Pro simulator and displayed the three example cuts. No physical phone was profiled. |

The paced measurement includes interprocess transport. With Python scheduling included, 28 completions arrived more than one period past their scheduled start. All expected samples were returned, including the 8,000-sample tail. Startup plus unpaced priming took about 299 ms. These are separate from the algorithmic 500 ms queue. A real audio route requires an output queue, stall testing, energy measurements and synchronized video. Never run the detector directly in the audio callback.

Core ML plan[^file-4] · Mac CPU run[^file-5] · Mac Neural Engine allowed[^file-6] · Paced stream[^file-7] · Waveform checks[^file-8]

### A conversion issue worth keeping in the regression suite

The first export normalized scores at half precision. It matched the top class on 2,355 of 2,356 demo frames, yet reported 27 DC detections versus 22 in Python. The current export uses the same FP16 encoder and computes a stable six-way softmax on the returned logits in Swift Float32. Mean absolute probability error on the example fell from 0.0000263 to 0.0000190. The top-class agreement stayed unchanged. Equal aggregate event counts still do not prove identical frame scores on every device.

## How the model was chosen

All candidates fine-tuned the [published encoder](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/commandrecognition_en_matchboxnet3x1x64_v2/-). The selected run used 9,524 original clips and 18,223 examples after augmentation. It saw 3,600 Kokoro clips, 313 retained Qwen clips, 1,356 Common Voice clips, 35 spontaneous crops, 2,067 Atlanta interview clips and 2,153 clean narration clips. The Atlanta material included 833 accepted word alignments and 1,336 clips labeled clean. The training-only character head learns from Wav2Vec2 outputs and is removed during export.

Development scoring used an equal grid of 40 threshold and hit-count pairs per model. The score weighted full coverage at 500 ms by 50% DC, 25% read speech and 25% Kokoro. Eligibility required at most six false masks per hour pooled over 6.97 hours of clean development interviews and narration. This is a research comparison rule. The target product still needs an agreed error budget.

| Training change | DC full / 152 | Read full / 24 | Kokoro full / 207 | Clean cuts/hour | Weighted score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Read speech plus first generator | 5 | 15 | 135 | 4.59 | 0.336 |
| Add expressive voices and spontaneous crops | 9 | 11 | 121 | 4.44 | 0.290 |
| Shorter lookahead with the same inputs | 1 | 13 | 98 | 4.44 | 0.257 |
| Add Atlanta interviews | 18 | 12 | 85 | 4.01 | 0.287 |
| **Add character supervision** | **24** | **12** | **101** | **4.30** | **0.326** |
| Add causal gain adjustment | 19 | 10 | 120 | 5.31 | 0.312 |

After examining development scores, I treated differences within one read-speech item (0.25 / 24) as a tie and preferred the candidate covering more spontaneous interview words. That choice favored 24 interview words over 5. The shorter-lookahead candidate covered 0 of 152 DC targets and 2 of 24 read targets at 250 ms under its selected settings. The bundled model uses 24 right-context frames, with its first output at 280 ms. Both presets need 8 consecutive frames. Thresholds are 0.995 and 0.999, with 170 ms before and 160 ms after the active region and a 10 ms scheduling reserve.

Selection evidence[^file-9] · Training log[^file-10] · Packaged checkpoint[^file-11] · Apple model[^file-12]

### Follow-up with confusing clean speech

After freezing the player, I trained another copy of Matchbox on 1,458 extra 2.4-second clips from the Atlanta training recordings. These were ordinary phrases the first model scored highly after excluding transcript turns with related spellings and unclear speech. The mining step took about 30 seconds. This fine-tune used 19,681 examples after augmentation and took 424 seconds.

At the six-cut development ceiling the new model scored 0.372. It fully covered 134 synthetic, 12 read and 26 interview targets at 5.74 clean cuts per hour. At a ceiling matching the original 4.30 cuts per hour, its best eligible setting covered 121 synthetic, 11 read and 21 interview targets at 3.44 cuts per hour. The original covered 24 interview targets. The new weights remain a separate experiment. The test interviews and calls were not reused to choose a new threshold or replace the player.

Training-only clip counts[^file-13] · Follow-up training[^file-14] · Development grid[^file-15]

## How much to trust these numbers

- The real-speech tests total 13.91 hours including negative-only narration. Each corpus answers a different question. Pooling them would hide the contrast between synthetic, read and conversational speech.
- The five Washington DC recordings contain four primary speakers. One recording contributes 109 of 172 targets. Named speakers do not overlap the separate development interviews. The evaluation covers three acoustic classes, and uses released forced alignments. The recordings were split into contiguous segments of roughly 12 seconds with padding around targets. Whole-call measurements are separate.
- The 34 two-channel calls are downmixed before analysis. Labels come from the supplier. Two calls without complete target times were excluded. Sixteen labeled words is a small sample. The Santa Barbara excerpts are especially uncertain, with only 14 of 90 labels clearing a 0.5 alignment score. Both are directional checks.
- Common Voice has three represented acoustic classes, repeated prompts and unknown speaker identities. Exact audio hashes are separated. The synthetic splits have separate voices and scripts within each generator. Earlier exploratory variants used some synthetic and read test data, so place more weight on the independent interviews and calls.
- The two pre-existing local stress recordings had approximate boundaries. The reference covered 1 of 17 estimated targets. Those recordings were excluded from training, the player and the tables above.
- All results concern six spoken English spellings. They say nothing about singing, musical backing, other languages, or a listener’s judgment of intelligibility. A cut removes the whole mix for that interval.

## Next decision

Prioritize speaker-diverse, permissioned conversations with independently checked start and end times. Include nearby clean sounds and clips where speakers run words together. Hold out complete speakers and recording sessions. Measure every version at the same clean-cut budget before paying for more synthesis or GPUs. Use the [local import and evaluation instructions](MATCHBOX.md#reviewed-speech) to add this evidence.

This is a **local, noncommercial research checkpoint**. The [CORAAL license](https://oraal.github.io/coraal) is CC BY-NC-SA 4.0. Review the rights to all data, particularly third-party crops, before any distribution or commercial work. See the [source inventory](MATCHBOX.md#sources-and-usage-boundaries).

[^file-1]: Research Mac · `artifacts/matchbox/native/all-sets.json`
[^file-2]: Research Mac · `artifacts/matchbox/frozen/results.json`
[^file-3]: Research Mac · `artifacts/matchbox/native/live-calls.json`
[^file-4]: Research Mac · `artifacts/matchbox/native/ane-plan.json`
[^file-5]: Research Mac · `artifacts/matchbox/native/cpu.json`
[^file-6]: Research Mac · `artifacts/matchbox/native/ane.json`
[^file-7]: Research Mac · `artifacts/matchbox/native/paced.json`
[^file-8]: Research Mac · `artifacts/matchbox/native/verification.json`
[^file-9]: Research Mac · `artifacts/matchbox/validation/selection.json`
[^file-10]: Research Mac · `models/matchbox/phonetic.json`
[^file-11]: Research Mac · `models/matchbox/detector.pt`
[^file-12]: Research Mac · `apple/Assets/Redactor.mlpackage`
[^file-13]: Research Mac · `artifacts/matchbox/mined/counts.json`
[^file-14]: Research Mac · `models/matchbox/mined.json`
[^file-15]: Research Mac · `artifacts/matchbox/validation/mined-x6/grid.json`
