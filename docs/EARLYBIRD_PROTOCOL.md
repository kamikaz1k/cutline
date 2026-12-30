# Comparing Earlybird and Nemotron without new training

The first experiment uses the [released Earlybird-29M recognizer](https://huggingface.co/sahilmahendrakar/Earlybird-29M/tree/b24d6bd6b92ab2a0ef31e438b775662d495c0860). The question is whether the words it reports during speech can support editing with **100, 250 or 500 ms of added playback delay**. A prediction made before a word ends can still be too late to hide its beginning.

This is a paired, exploratory reanalysis of previously studied test material. The Nemotron outcomes were already known. No training, task-specific layer, keyword prompting, threshold fitting or selection of favorable examples is part of this test. Repeat a promising finding on unseen shows with human-reviewed word and phoneme boundaries before using it as a product estimate.

## Inputs and decisions

- Preserve the app's [19-minute Mac comparison](../podcasts/Comparison.md) as the primary continuous test. Check the digest of the raw 16 kHz mono PCM and the complete WAV against both the original replay and the bundled copy. The label file is withheld from the decoder. All 236 excerpts are played consecutively. The buffer and recognition clocks run through the joins. The 116 targets span 78 recordings. Controls consist of 60 ordinary and 60 similar-sounding excerpts. The sample is deliberately rich in targets.
- Check generalization of that comparison to the [larger podcast benchmark](DETECTION_FIRST_SOUND.md) using all 10,610 clips in frozen order. This test contains the smaller set, so do not combine their denominators. As in the original large replay, reset the decoder on every clip. There are 951 transcript targets, 938 of them timed. Use the untimed examples for transcript counts only. Check each source PCM hash. Retain every ordinary and similar-sounding control even if the reference transcript seems wrong.
- Use the original 4-bit Nemotron 3.5 ASR Streaming 0.6B Staged + text trace. It has a pre-existing task-specific classifier and a text fallback. This is the detector in the app. Also report the spelling-only recognizer outputs stored during the same large replay. They share the recorded computation cost of the joint pass.
- Use Earlybird's unchanged 4-bit release, local tokenizer, and one CPU thread. The supplied loader unpacks the weights to floating point. Use the live streaming method, with next-word guesses disabled for the primary result. Consider all in-progress spellings immediately. Never require later stability or revise a committed alert. The released model completes partially heard words even when next-word guesses are off.
- Use the project's six spellings and five classes. Fold case, strip surrounding punctuation and preserve internal apostrophes. Combine the two F-word forms into a single class. Keep the highest count seen of each class per decoder, like the app's provisional Apple Speech path. Limit same-class alerts to one per 720 ms across windows. A withdrawn first spelling can both trigger a false cut and suppress a later alert.
- For uninterrupted speech, start a new decoder every 60 steps and warm it on 20 steps while the previous decoder is active. Each decoder sees up to 6.4 s. The second decoder's first 1.6 s prime its counts only. The outgoing decoder remains responsible for alerts during overlap. Charge both computations. No reference boundaries, silence detection, or future audio determine a handoff.
- Re-score confidence floors of 0.50 and 0.90 on the same observations as sensitivity checks. Keep the no-floor result primary irrespective of measured performance. In a separate 19-minute pass, enable the default two next-word guesses. Count target guesses made before onset separately from acoustic recognition. Also simulate accepting guesses at 0.50 and without a cutoff. Neither may retroactively change the primary run. Compare these with the in-progress words from that same pass to control for extra decoding work.

## Time and edits

- The first tick receives 20 ms of PCM. Put 60 ms of zeros to its left to fill Earlybird's first 80 ms input, then deliver only the next 80 ms at every tick. Every step is due at 20 + 80n ms in both engines. The initial silent prefix is never subtracted from the model's actual compute time. Use independent pre-warmed streams for the scored audio.
- In the continuous replay, charge actual wall time, input scheduling and backlog. Append and charge at least three seconds of silence to let the last prediction arrive. Keep the original Nemotron measurements. These are separate runs on the same Mac, with different runtimes and machine load. Record all steps including outliers. In the isolated study, follow the original [service-time replay](../detection/replay.py). The availability time of a step is the later of the previous completion and the new audio tick, plus its measured computation. Use the identical silent drain and rounding. Neither test claims iPhone speed.
- To isolate timing from host contention, also replace both costs with a common 20 ms per step and separately with zero. Those results are hypothetical. Keep the editing guard even in these scenarios. Interpret isolated timing with care because its 938 word starts are all aligned to an 80 ms grid. The continuous test has several different offsets.
- Use the two original matching conventions. The app associates the first available same-class alert from onset through three seconds past the word and resolves overlaps in favor of the latest eligible word. The isolated study allows one second past word end and takes the oldest eligible reference. Each alert and target can match at most once. A guess before the marked onset does not count as recognition.
- Use the original output policy in both tests. Charge a 20 ms safety margin, subtract the playback delay and round forward to the next 20 ms block. Mute through 240 ms after the last submitted input sample, clipped to the track end. Later alerts cannot reach samples already played. Merely being ready by the deadline is insufficient if an ending remains audible.
- **Strict** requires the matched alert's edit to cover the entire marked word. **First phoneme allowed** includes strict passes and requires coverage from the estimated onset of the second sound through the entire ending. If the first transition is unknown, require strict coverage. Report sensitivity to a 40 ms earlier or later transition and the subset on which two alignments agree. These are estimated phone boundaries, not listener judgments.
- Separately compute the app's original merged-edit scores. These may include incidental coverage by a neighboring or wrong-class alert. Track controls touched, edited milliseconds, recognition from onset, clipped endings, false alerts per ordinary hour, and similar-sounding examples. The latter two rates are most informative on the larger test.
- For paired differences, bootstrap target-bearing recordings 5,000 times with both models' decisions for each occurrence kept together. Positive values favor Earlybird. These intervals describe sampling variation of paired recordings, excluding variability in alignments and machine scheduling.

## Stopping point

The continuous replay and the separate next-word forecast experiment finished. The additional isolated test paused at batch 108 of 354 to limit the run time. The saved prefix contains 3,240 clips and 385 timed words. The rest of the corpus and a possible repeat of the continuous replay remain unmeasured for Earlybird. The first run includes its scheduling stalls.

## Files and retention

Keep original PCM, anchors, weights, inference code, license and environment pins. The [adapter](../detection/earlybird_stream.py) verifies the checkpoint SHA-256 and source Git object ID against the pinned [release](https://huggingface.co/sahilmahendrakar/Earlybird-29M/blob/b24d6bd6b92ab2a0ef31e438b775662d495c0860/earlybird.py). The [paired runner](../podcasts/Scripts/stream-earlybird.py) records the dispatch time, cost and target evidence on every step. The [isolated runner](../detection/earlybird_corpus.py) stores per-step times, sparse evidence and irreversible alerts in resumable groups of 30 clips. Neither sends speech to a service. Only aggregate numeric progress goes to the existing private dashboard.

## Reproduce locally

Run from the project root. Reuse the cached directory under `models/detection/earlybird` and the two existing Python environments. The environment containing Torch and Transformers is isolated from the app and from the [original evaluation tools](DETECTION.md). The checked-in dependency list documents the inference versions on Apple silicon. It does not install an inference package from a moving branch.

```sh
export PYTHONPATH=. HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
EB=.earlybirdenv/bin/python
SC=.trainenv/bin/python
P=artifacts/podcasts/earlybird
"$EB" -B -c 'from detection.earlybird_stream import verify; print(verify())'
"$EB" -B podcasts/Scripts/score-earlybird.py "$P/test-earlybird.json"
"$EB" -B podcasts/Scripts/score-earlybird.py "$P/test-guesses.json"
"$EB" -B podcasts/Scripts/check-earlybird-player.py "$P/test-earlybird.json"
"$EB" -B podcasts/Scripts/listen-earlybird.py
"$SC" -B -m detection.earlybird_snapshot 3240
"$SC" -B -m pytest -q detection/tests/test_earlybird.py detection/tests/test_first_sound.py detection/tests/test_mask500.py detection/tests/test_audit.py detection/tests/test_deadline_audit.py detection/tests/test_staged.py
node --test matchbox/tests/dashboard.test.js
```

The Swift check uses the existing Mac PairChecks executable built by the paired lab. It supplies Earlybird as the second trace in a temporary two-input fixture, verifies every rendered excerpt, and leaves the app's Apple Speech data untouched. The snapshot scorer checks the service times in the saved subset, reconstructs the queue, and verifies coverage with the existing first-sound scorer. To resume the optional full run in place, use `nice -n 10 "$EB" -Bu -m detection.earlybird_corpus --monitor` in this environment. After the remaining batches finish, use `"$SC" -B -m detection.earlybird_eval` and `"$EB" -B -m detection.earlybird_progress corpus`.

For a **fresh measurement**, choose a new output directory. Scoring always uses the original Nemotron replay. The following commands do not broadcast progress. Add the optional `--monitor` switch to the recording commands only when running the private monitor. A paused large run resumes at the next unsealed batch using the same directory, adapter, release and processing script.

```sh
R="$P/$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$R"
wav=artifacts/podcasts/paired/test.wav
nice -n 10 "$EB" -Bu podcasts/Scripts/stream-earlybird.py "$wav" "$R/test-earlybird.json"
"$EB" -B podcasts/Scripts/score-earlybird.py "$R/test-earlybird.json"
nice -n 10 "$EB" -Bu podcasts/Scripts/stream-earlybird.py "$wav" "$R/test-guesses.json" --guesses 2
"$EB" -B podcasts/Scripts/score-earlybird.py "$R/test-guesses.json"
nice -n 10 "$EB" -Bu -m detection.earlybird_corpus --directory "$R/corpus"
"$SC" -B -m detection.earlybird_eval --directory "$R/corpus"
```

If the cache is unavailable, use the official pinned release above. Retain the license, notice, model card, Python file, configuration, generation configuration, packed weights and both tokenizer files. Save the public model API response with file digests as `hf-info.json`. Review the upstream source before running it. No audio download is required on the original Mac.

```sh
uv venv .earlybirdenv --python 3.11
uv pip install --python .earlybirdenv/bin/python -r podcasts/Scripts/earlybird-requirements.txt
rev=b24d6bd6b92ab2a0ef31e438b775662d495c0860
repo=sahilmahendrakar/Earlybird-29M
cache=models/detection/earlybird
mkdir -p "$cache"
curl -fLsS "https://huggingface.co/api/models/$repo/revision/$rev?blobs=true" -o "$cache/hf-info.json"
for file in LICENSE NOTICE README.md earlybird.py config.json generation_config.json earlybird.safetensors tokenizer.json tokenizer_config.json
do
    curl -fLsS "https://huggingface.co/$repo/resolve/$rev/$file" -o "$cache/$file" || break
done
.earlybirdenv/bin/python -B -c 'from detection.earlybird_stream import verify; print(verify())'
```
