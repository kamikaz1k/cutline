# E18 · TinyASR experiment plan and replay instructions

Started 30 December 2026. [Results and recommendations](TINYASR.md) · [Aggregate comparison](tinyasr-comparison.csv)

**Looking for the app?** Follow the [Build 12 setup](../podcasts/README.md#prepare-a-mac) and [player comparison](PODCAST_PLAYBACK.md). This notebook records the earlier research protocol. Replaying it requires the original experiment environment, including research-only modules, recordings and cached predictions. The public build needs none of those inputs.

## Questions and plan

1. **Does TinyASR recognize these words?** Run each of the four English-capable INT4 packs on a fixed development sample. Compare the completed file and the first usable live hypothesis. The former has access to the entire clip and gets no credit for live detection.
2. **Where does latency come from?** Compare the stock stream, low-CPU mode and repeated decodes of the most recent 1.28–1.92 seconds every 80, 160 or 320 ms. Feed only arrived samples. Reuse one trace for all playback delays, the spelling rules and confirmation policies. Report compute time, backlog and the time at which text appeared.
3. **Can a downloaded episode benefit?** Evaluate timestamp-based edits separately. Start with the Apple Speech player's 320 ms lead and 360 ms tail. Try shorter edits on development speech. Compare overlapping windows with a fixed, bounded preview to completed files. Probe longer recordings for boundary effects.
4. **Would the two models help each other?** Compare paired misses, clean alerts and the cost of a second model. Count recoveries and losses separately. A union that exceeds either clean limit is ineligible. A second pass can confirm a live alert only if its result arrives before the edit deadline.
5. **Decide before testing.** Screen on 144 development clips selected by a fixed hash of the audio, including 64 timed target clips (72 words), 48 soundalikes and 32 ordinary controls. Verify promising candidates on the larger development split (764 words). Freeze finalists and edit rules before running them on the existing test split. Use the test once for comparison. Further tuning requires a fresh check.

No training, phone changes or cloud audio transfers in this experiment. Two background workers each own a single-threaded CPU decoder. Parallelize packs and independent recordings, never consecutive updates to a session. Scripts keep checksummed inputs local. Outputs store target-class events, times and costs, without transcripts.

### Pack screen

All four multilingual packs support an explicit English setting. The names indicate their other languages. Each size below includes the shared voice activity detector once. These timings used the native CPU runtime. There was no conversion to Core ML.

| English pack | Installed files, MB | File / 72 | Live 100 ms | 250 ms | 500 ms | Live ordinary / similar |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| en-ru-uk | 40.46 | 68 | 6 | 28 | 46 | 0 / 2 |
| en-es-it-pt | 39.13 | 66 | 4 | 26 | 43 | 0 / 1 |
| en-fa | 36.82 | 68 | 3 | 25 | 37 | 0 / 0 |
| en-km | 36.82 | 65 | 5 | 25 | 42 | 0 / 2 |

All four completed-file results had zero alerts on the pilot's 32 ordinary and 48 soundalike clips. Retain both packs that covered 68 words. Use en-ru-uk for live timing, where it led at all three delays. The matching Nemotron references covered 22, 52 and 60 on the three live clocks.

## Measures

Keep the [standard live test](CADENCE20_PROTOCOL.md) separate from prerecorded editing. One alert can claim one word of the correct class. The mute must run from the end of the first phoneme through the end of the word. Missing alignments require a whole-word mute. The live clock includes measured processing, earlier queued work, the 20 ms playback reserve and 10 ms cut rounding. Start with a fixed 240 ms extension after the last sample heard. Never move the decision back to the recognized word's timestamp. Ignore end-of-clip flushing for live credit.

| Delay | Current leader | Timely words / 938 | Minimum for a compact candidate | Max ordinary alerts | Max soundalike alerts |
| --- | --- | ---: | ---: | ---: | ---: |
| 100 ms | Tuned Nemotron | 156 | 149 | 24 | 4 |
| 250 ms | Tuned Nemotron | 602 | 572 | 21 | 5 |
| 500 ms | Original Nemotron | 741 | 704 | 26 | 13 |

The six benchmark spellings map to five acoustic classes. The app's expanded vocabulary is a separate check. Count ordinary and soundalike alerts separately before merging mutes. For recorded audio, also report whole words, extra time muted and false cuts. File and long-preview scores never replace a row in this table.

## Follow-up checks chosen during development

The first pilot suggested two paths. The second screen uses 512 other development clips with 137 target words, 128 soundalikes and 256 ordinary clips. Every setting below uses the same replay of the en-ru-uk pack. The script measures the rolling decoder end to end, including the extra telemetry. It checks 1.28 seconds of recent audio every 80 ms. An alert older than 480 ms by the model's estimated start is stale. Once triggered, the edit holds through 400 ms after the audio heard. The cooldown is 720 ms per class.

| Decision | Trigger |
| --- | --- |
| Immediate | First observation |
| Minimum score | Weakest lexical token reaches 0.40 or 0.70 |
| Selective | Act at 0.70 or 0.95, otherwise require two consecutive observations |
| Confirmed | Two consecutive observations, either unfiltered or each at least 0.40 |

Two observations must come from different updates, agree on class and put the starts within 240 ms. A later observation cannot backdate the decision. These raw token scores are uncalibrated. The separate instrumented build exposes existing token log probabilities while ignoring punctuation. Every target-bearing 80 and 160 ms window in the pilot was re-decoded to check that hits and times stayed identical.

The development references use the established 16 ms / 8 ms service simulation for Tuned and 16 ms for Original. The replay reproduced the two saved development totals on their original 20 ms edit grid before switching to 10 ms. The raw test reference counts were reproduced independently. On development, full-split live alert ceilings are 14 / 2, 16 / 6 and 20 / 9 at the three delays. Reject a policy as soon as its accumulated false alerts exceed either ceiling. A small pilot cannot pass the full gate.

Replay all 764 timed development words to measure speed and coverage even if clean-speech limits end a run early. Require at least 95% of the reference's timely mutes at the same delay. That means at least 132 of 138, 502 of 528 and 599 of 630 at 100, 250 and 500 ms. For each delay, select the eligible rule that covers the most words, breaking ties by the fewest clean alerts and then the least time removed outside targets. Only a rule passing the complete development check can advance to live testing.

Replay each qualifying live rule on the test once and display the same trace at all three delays. Scores at delays that already failed development are descriptive only and cannot advance. The 8 ms service replay is also diagnostic. Both test-set alert counts and the 95% minimum must hold at a delay that qualified on development. No new test threshold is selected.

For prerecorded speech, compare en-ru-uk, en-fa, their union and agreement. Pair by class and the closest estimated start within 320 ms, once per detection. The first pack supplies the times for a shared hit. The primary playback comparator is Original Nemotron with a precomputed 500 ms start and 240 ms hold. This reproduces its [755 accepted and 732 whole words](PHONE_VALIDATION.md#playback-tradeoffs-on-those-same-words). It has a separate clock from the live benchmark. Precomputed TinyASR edits use their reported times. Match a reported start to the closest unclaimed same-class word from 320 ms before onset through 320 ms after its end. Count only edits that actually cover the required interval.

Choose shorter edits on the development split alone. Search lead times of 40–320 ms and tails of 200–480 ms in 40 ms increments. Minimize seconds removed outside marked words and on controls, losing at most one percentage point of both timely and whole-word coverage relative to 320 / 360 ms padding. Freeze these settings before scoring the test. The primary maximum is 26 ordinary and 13 soundalike alerts. The larger app vocabulary is a sensitivity check.

Use the existing 19-minute joined listening test and 16 uninterrupted Open Yap conversations to check scan scheduling. Feed the native recorded-file decoder in 320 ms blocks. Compare an overlapping 4.8 s scan every 1.6 s that retains the most recent 960 ms for the next decision. Apply playback deadlines to the processing completion time for each piece. Only the physical end of a recording can flush the decoder. These conversations have sparse labels. Unmatched alerts can include real words missing from the transcript.

### Shorter edit and continuous playback checks

The two-pack union led on the development split, followed by en-ru-uk alone. Longer predicted words tended to need less extra time at the end. Before looking at the test, freeze one optional shorter-edit rule per single pack and for their union. Keep 320 ms of lead. Allow up to 320 ms after the estimated end, but stop adding time at a fixed distance from the estimated **start**. Never shorten the recognized word itself. Compare distances from 320 to 640 ms in 40 ms increments, plus no limit. Choose the shortest total time outside marked words and on controls that stays within one percentage point of the 320 / 320 result on both accepted and whole words. Keep the fixed edits as the primary comparison.

Run both single packs on the two continuous playback samples using the same 320 / 320 edit. For the union, combine only edits that could actually be produced by two independent scans. A precomputed union can use both transcripts. Score the same shorter edit as a secondary check. Do not pick new settings based on any of these samples.

In a parallel replay the earlier delivered hit wins. Suppress at most one later hit in the other stream when it has the same class and a start within 320 ms. Calculate each clock from a separate single-worker run, so the combined result models two available workers without measuring processor contention. When both passes are complete before playback, prefer the en-ru-uk time as on the clips.

Measure actual two-worker cost separately on the 19-minute mix. Decode both packs once in sequence, then start both together in separate processes. Repeat that comparison for the native file pass and 4.8 s overlapping windows. Verify every candidate class, timestamp and audio position against the first runs. Time the scans with weights loaded and the WAV present, excluding process startup. Measure the overlapping interval directly. Do not substitute these costs retroactively into the primary results.

For the 19-minute mix only, also check two faster schedules to locate the transition between live and podcast use. The 2.56 s scan runs every 640 ms and keeps 480 ms for the next update. The 1.6 s scan runs every 160 ms and keeps 320 ms. Count each estimated start once per pack. Evaluate the same 100 ms to 30 s range and completed playback for every schedule. No tuning on the listening mix.

For a **downloaded** file, separately play back the native single-pack results at their actual elapsed delivery times. Assume the model is loaded and the decoded WAV is present when the user presses play. Wait 0, 100, 250, 500, 1,000 or 2,000 ms before releasing audio. Include file reads, checks, inference, parsing, earlier work and a 20 ms playback reserve. This test permits unrestricted future audio. Record the loading cost and, as a sensitivity check, add that initialization time to each recording. This cannot estimate MP3 decoding, network availability, seeking, background suspension or phone speed.

Check sensitivity on conversations by replacing the start, end and opening sound with the existing second alignment for 20 of the 22 words. Retain the original bounds for the other two. Repeat the single-pack native completed scan and the three-second overlapping replay with both frozen edit lengths. This additional check was prompted by the native result and does not select new settings.

As an additional startup stress test, simulate a jump to each marked word in the listening mix and another one second earlier. Give the native en-ru-uk decoder a loaded model, in-memory PCM and 1.6 s of preceding audio. Start a new session for each seek. Scan up to 25.6 s beyond the playhead in 320 ms blocks, finalizing only at the physical recording end. Charge actual delivery, a 20 ms reserve and the same timing grid. These targeted seeks deliberately stress the first word after a jump and do not estimate the frequency of random playback failures.

After the native seek test, check one possible remedy. Immediately decode one complete 4.8 s window with the same 1.6 s history and 3.2 s of downloaded future. Compare the same waits, with a 20 ms reserve. Also jump to each clean clip's midpoint and count how often an edit touches the first second of playback within the clip. This tests a local-file shortcut. It requires access to the whole window at the time of the jump.

### Cross-check on different podcasts

Use the [phone validation](PHONE_VALIDATION.md) sample at its original start phase, with no new choices. The separate independent and exploratory groups contain 22 and 77 words. Check 4,920 more ordinary clips and 840 more soundalikes, keeping the two counts separate. Compare to the archived Original 500 ms app masks on the same inputs. Its 11 ordinary and 11 soundalike alerts set the separate limits for this new sample. Keep the groups separate from the 938-word test. Use the six benchmark spellings first. Repeat with the player's word list as a sensitivity check.

### Optional second detector

The smaller en-fa pack and the current app each covered 637 of 764 development words. Each missed 82 words the other covered. That prompted one extra **prerecorded** experiment before opening the test results. Keep the smaller pack's edits with 320 ms of padding on either side. Suppress an Original Nemotron alert of the same class within 160 ms before the transcript start through 720 ms after its end. For the remaining alerts, search the 32 subsets of five word classes on development. Require at most 20 ordinary, 9 soundalike and 9 unmatched alerts on target clips. Rank by coverage, then fewer clean alerts and less surrounding speech removed. Each system pairs its detections with the reference separately. A TinyASR match takes precedence, including when its edit falls short.

The frozen selection accepts fallback detections only for the second acoustic class, the S-word. It produced 668 timely mutes with 20 ordinary and five soundalike alerts on development. An unrestricted union reached 719 but produced 26 ordinary alerts and 17 unmatched alerts on positive clips. Keep it as a diagnostic only. This experiment reuses saved Nemotron decisions and would require both models in a player.

### Timing ablation

Use a separate build of the pinned Rust code and the same en-ru-uk weights. Vary the encoder chunk between 320 and 160 ms and the requested sentence refresh interval among 320, 160 and 80 ms. The shipping 320 / 320 configuration is the control. Keep the decoder's voice activity checks, minimum gap between refreshes and beam width of four. A request for an 80 ms refresh does not guarantee an update every 80 ms. The encoder itself has 128 frames of history at 50 Hz and a largest downsampling factor of eight. The 160 ms option uses eight frames. This untrained change is experimental.

Separately, reuse the 80 ms rolling-window observations with 8 ms of simulated service time to isolate how much a faster processor could buy at the same decisions. This changes the playback clock only. Keep all 20 ms of safety reserve and the same cut grid.

| Pilot setting, en-ru-uk | 100 ms | 250 ms | 500 ms | Ordinary / similar | Speed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock 320 / 320 ms | 6 | 28 | 46 | 0 / 2 | 6.08× |
| Low CPU | 4 | 21 | 33 | 1 / 1 | 12.16× |
| Block 160, refresh 320 ms | 6 | 29 | 49 | 0 / 2 | 6.04× |
| Block 320, refresh 160 ms | 10 | 37 | 57 | 0 / 2 | 3.72× |
| Block 160, refresh 160 ms | 12 | 39 | 59 | 0 / 2 | 3.79× |
| Block 320, refresh 80 ms | 13 | 42 | 55 | 0 / 3 | 2.95× |
| Block 160, refresh 80 ms | 12 | 38 | 52 | 0 / 3 | 2.92× |
| Recheck 1.92 s every 320 ms | 6 | 30 | 51 | 2 / 2 | 7.16× |
| Recheck 1.6 s every 160 ms | 16 | 45 | 56 | 1 / 2 | 3.94× |
| Recheck 1.28 s every 80 ms | 21 | 49 | 58 | 1 / 5 | 2.28× |

All rows here use the same 72 words and a 240 ms hold. Rechecks use greedy decoding on a fixed history. The subsequent confidence screen uses a longer hold and a staleness limit. The 160 ms refresh gave the largest native gain. Requesting updates twice as often again cost more compute and lost 500 ms coverage. Shorter chunks here use the same weights.

## Additional edit-placement diagnostic

This diagnostic was proposed **after** the primary test results. It cannot change the finalists. Original produced more word matches than the single TinyASR pack but covered fewer complete intervals. The two systems match different types of timestamps, so match counts alone cannot establish transcription quality.

Use the saved detections with a fixed 740 ms edit for each system. Anchor it to the Nemotron alert time or the TinyASR word start. On development only, try leads from 0 to 740 ms in steps of 20 ms. Choose the most accepted words, then most whole words, then least surrounding audio. Preserve the existing matching and count limits. A clip edge can still truncate the edit. Compare the locked positions on test. Separately show what happens if the player moves Original's start back 750, 1,000 or 2,000 ms with the shipped 240 ms extension. These are retrospective options for downloaded material, with no live credit. Keep the original 500 ms comparison.

## If a training round is warranted

Use separate experiments to tell noisy recognition from late recognition. Classify a miss as no matching word, correct word delivered late, or correct word with a bad edit boundary. Track those counts by word class. Invest first in the branch responsible for the largest share of misses on **new development** recordings.

Start with an exact replay of a float checkpoint converted back to INT4. Keep the [pack configuration](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/checkpoints/float32/en-ru-uk/config.json), vocabulary, tokenizer and language order. Check waveform-to-word parity and export before launching costly jobs. Keep general speech in the training mix, include hard soundalikes and exclude every evaluation speaker and recording. Preserve at least one untouched continuous set for confirmation.

| Parallel job | Change only | Improvement to look for |
| --- | --- | --- |
| A · Timing | Keep the encoder frozen and learn word boundary offsets from training alignments. | Remove less neighboring speech at the same alert count and within one percentage point on both coverage measures. |
| B · Early signal | Use a small five-class trigger on causal encoder frames, with clean negatives and truncated words. | A valid trigger before the final spelling appears, measured by first usable alert at 100 and 250 ms. Measure the time the encoder actually makes each frame available. |
| C · Recognition | Adapt the normal transcription objective on the same real speech and general replay. | Fewer missing target words in completed transcripts without more clean alerts. |
| D · Emission time | Compare against C with an added training incentive to emit earlier. | Faster token delivery than C at equal alert ceilings. Verify the loss implementation for this pack first. |

[FastEmit](https://arxiv.org/abs/2010.11148) motivates D. It does not establish a gain for this model or provide a ready-made TinyASR option. If delivery is limited by a 320 ms block, test shorter supported chunks separately before attributing a change to training.

On a future Modal run, share a read-only cache of permitted training files and public weights. Run one compatibility check, then independent jobs with the same speech duration, order and seed. Start A and B from the same cached causal frames where possible. C and D each need their own training process. Keep only the winners on a separate validation split for the slower INT4 and phone tests. Use the same initial seed for a matched comparison and repeat the winner across seeds. Keep private evaluation audio local. No remote job is part of this study.

## Sources

- [Telegram's public model card](https://huggingface.co/TelegramMessenger/TinyASR) lists INT4 packs and full-precision checkpoints. The [checkpoint manifest](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/checkpoints/manifest.json) identifies all four English packs as Zipformer models. Use the English language code for every pack. Silero VAD is shared.
- [Native decoder](https://github.com/dkaraush/tinyasr/tree/c2e03f26442ab2e4b9e14c3919a85eede2f86d84) and [live scheduling](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src/session.rs). All four report 320 ms chunks. Partial words can change when the decoder reconsiders speech. Published file throughput measures a different workload from this live replay.
- [File decoding](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src/file.rs) can hold back a sentence for up to 20 seconds of audio. [Word timestamps](https://github.com/dkaraush/tinyasr/blob/c2e03f26442ab2e4b9e14c3919a85eede2f86d84/src/text.rs) compensate for model delay. An accurate timestamp can therefore arrive too late to use on live speech.
- [Training and export guide](https://huggingface.co/TelegramMessenger/TinyASR/blob/0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239/train/README.md) covers the full-precision checkpoint, quantization-aware training and INT4 export. This study uses the available INT4 models unchanged.

## Reproduce

Use Python 3.11 with NumPy, curl and stable Rust with the 2024 edition. Start in the project root with the existing [local evaluation corpus](PODCAST_PROTOCOL.md) and first-phoneme alignments. The setup step can also use the local pinned downloads.

```sh
python -m detection.tinyasr.prepare
nice -n 14 python -m detection.tinyasr.run scout --modes file live --workers 2
```

Batches of 16 clips under `artifacts/tinyasr/runs` can be resumed with the same command. Keep raw traces and downloaded models out of version control.

### Running several experiments

Run `python -m detection.tinyasr.progress` for completed clips, percentage, scan speed, estimated time and the live control counts. Add `--all` for finished jobs. A speed of 10× means 10 seconds of audio per second of decoder work. For multiple workers this figure uses the sum of their processing times. Elapsed batch progress reflects parallelism.

The worker count applies to independent pack and decoding combinations. For a single configuration, `run` splits batches over independent decoders, restoring the input order before writing. Each runs the compiled Rust engine on one CPU thread. The local limit was two low-priority workers on a 10-core M1 Max with 32 GiB of memory. Numbers include recognition and extraction of target events after each push. Model loading, reading WAVs and post-hoc grading are separate, except for the downloaded-file replay described above. Reuse each trace across the three delays and every decision threshold. Report dual-pack scan speed from their summed compute time. It assumes one worker doing both passes.

The experiments store 16 clips per batch and one result per uninterrupted conversation. Use the same command to resume a stopped run. Each process verifies the ordered audio hashes, pack, runtime and decoding settings before reusing saved batches. Timing will vary across machines. Replaying the saved outputs should reproduce the aggregate metrics exactly on the same build. The recording and training assets stay outside source control.

For [measured parallel speed on the listening mix](TINYASR.md#how-much-time-does-parallel-scanning-save), run `python -m detection.tinyasr.parallel` after both packs finish the mix. It checks both passes against the saved outputs and times the interval from the first scan starting to the last scan finishing. Use `--serial-only` and then `--parallel-only` to run the two phases separately. The results are saved under `artifacts/tinyasr/episodes/mix/parallel.json`.

1. Start the four English pack comparisons. Skip poor candidates before scheduling expensive rolling decodes.
2. In one worker, compare shorter rechecks. In another, check a recorded-file finalist on the entire development set. Choose edit padding after both recorded runs finish.
3. Run the 512-clip screen on audio disjoint from the pilot. Continue on remaining development controls, alternating 16 soundalikes with 16 ordinary clips until the soundalikes run out. Stop only when every frozen rule fails a hard count limit or all controls are exhausted. Keep cumulative counts as lower bounds if stopped.
4. A future larger fleet can split jobs by model, mode and complete recording. Each worker should keep one loaded model, write a batch atomically and key it by the manifest, decoder, pack and settings. Do not partition an active recognizer at a word boundary. The present runs keep speech local and use no paid resources.

The following commands use the same Python environment as the setup above. Use `--partial` with the evaluator to check an unfinished run. Parallel groups can run in separate terminals with one worker per terminal.

```sh
python -m detection.tinyasr.references
nice -n 14 python -m detection.tinyasr.run scout --packs en-ru-uk --modes p160 low pod greedy p80 --workers 1
nice -n 14 python -m detection.tinyasr.run dev --packs en-fa en-ru-uk --modes file --workers 1
python -m detection.tinyasr.evaluate scout
python -m detection.tinyasr.probe
nice -n 14 python -m detection.tinyasr.diagnose --modes p160 p80
nice -n 14 python -m detection.tinyasr.run screen --packs en-ru-uk --modes qp80 --workers 1
python -m detection.tinyasr.policies scout
python -m detection.tinyasr.policies screen
nice -n 14 python -m detection.tinyasr.controls
python -m detection.tinyasr.padding
python -m detection.tinyasr.recorded dev --calibrated
python -m detection.tinyasr.hybrid dev
python -m detection.tinyasr.timing
nice -n 14 python -m detection.tinyasr.run scout --packs en-ru-uk --modes block160 refresh160 both160 refresh80 both80 p320 --workers 1
python -m detection.tinyasr.trim
python -m detection.tinyasr.recorded dev --trim
python -m detection.tinyasr.recorded dev --trim --app
python -m detection.tinyasr.recorded dev --calibrated --app
```

After freezing the recorded comparison, run independent pack pairs. Run one command at a time below on a two-worker machine, or give each one worker if another job is active. The parallel timing command needs two available workers. The last three lines check whether to advance a live recognizer. With no eligible rule, the live command exits before decoding any test audio.

```sh
nice -n 14 python -m detection.tinyasr.run test --packs en-fa en-ru-uk --modes file --workers 2
python -m detection.tinyasr.recorded test
python -m detection.tinyasr.recorded test --calibrated
python -m detection.tinyasr.recorded test --calibrated --app
python -m detection.tinyasr.recorded test --trim
python -m detection.tinyasr.recorded test --trim --app
python -m detection.tinyasr.hybrid test
python -m detection.tinyasr.recorded dev
python -m detection.tinyasr.placement
python -m detection.tinyasr.audibility
nice -n 14 python -m detection.tinyasr.run fresh --packs en-ru-uk en-fa --modes file --workers 2
python -m detection.tinyasr.fresh
nice -n 14 python -m detection.tinyasr.playback mix --workers 2
nice -n 14 python -m detection.tinyasr.seek
nice -n 14 python -m detection.tinyasr.seek --window
nice -n 14 python -m detection.tinyasr.parallel
nice -n 14 python -m detection.tinyasr.playback long --workers 2
nice -n 14 python -m detection.tinyasr.run timed --packs en-ru-uk --modes qp80 --workers 1
python -m detection.tinyasr.finalists
nice -n 14 python -m detection.tinyasr.live --workers 2
```

The full historical study also needs the local Nemotron decision archive, downloaded podcast playlists, the 19-minute listening mix and their labels. The [fresh data protocol](PHONE_VALIDATION.md) explains the independent samples, sources and limitations. Model setup alone does not provide those research assets.

Use `--score-only` with `playback` to recompute all durations without accessing the waveform. It reads completed recordings only. The two timing variables in the CSV have different meanings. `preview_ms` limits how far ahead the scanner can see, or describes the historical reference edit. `startup_ms` delays playback of a downloaded file whose entire future is already available. A blank entry means that field does not apply. Unmarked cuts can include words absent from the sparse transcripts.

```sh
python -m detection.tinyasr.export
python -m detection.tinyasr.export --check
python -m pytest -q tests/test_tinyasr*.py
```
