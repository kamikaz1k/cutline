# Cutline · on-device speech redaction

This research prototype has three ways to run the same small detector. The iPhone app compares two versions of a local file. The Swift command line can filter a continuous PCM stream or render a file. The Python tools create training data, fine-tune the network, and replay timing decisions against word labels.

The player starts with synthetic speech. **Both tracks can contain explicit language.** The model misses words and sometimes replaces clean speech. Treat the results as a listening experiment. This build controls only audio that is supplied to it. It has no microphone entitlement, no system-wide audio capture, and no hosted inference.

The current experiment covers spoken English and the six words in [the original word list](../keywords_raw.txt). The two related F-word forms share one output class. The filter acts on the entire mix for the selected interval. It cannot isolate a single voice. There is no singing or music evaluation in this run.

## Listen and test

The [results and limitations](MATCHBOX_RESULTS.md) describe the specific bundled checkpoint. The research Mac stores the original at `apple/Assets/Example.wav` and the filtered example at `artifacts/matchbox/Filtered.wav`. These files stay local. This listening clip combines eight prompts from two synthetic speech generators, recorded before choosing the deployment settings. It is separate from the real-speech evidence.

1. Open [Cutline.xcodeproj](../apple/Cutline.xcodeproj) in Xcode. The Core ML package, signal-processing constants, and example are already in the project. No Python environment or training data is required to use the player.
2. Choose the Cutline scheme. Use a simulator for the UI. For the iPhone 17 Pro choose a signing team and a unique bundle identifier if Xcode requests one, then run a Release build on the phone.
3. Press Play. Switch between Filtered and Original at the same playback position. The tinted segments are replacement intervals. Open a local audio file from Files for a personal check. Begin with a short file. This comparison player stores its decoded analysis copy in memory and writes an edited file to its temporary directory.
4. Try the delay settings and Bleep or Mute. The comparison player scans the file in advance and applies the deadlines that would hold at each delay. The setting is a simulated playout budget. It does not make you wait that many milliseconds every time you press Play.
5. Expand Run details to inspect preferred Core ML device assignments, compare CPU-only operation, or jump to a replacement. [MLComputePlan](https://developer.apple.com/documentation/coreml/mlcomputeplan) describes preferred execution devices. Confirm actual utilization, energy and sustained latency with Instruments on a physical phone. The simulator has no phone Neural Engine to measure.

### Native command line on the Mac

Run commands at the repository root on Apple Silicon with full Xcode installed. Choose a fresh output filename. The renderer keeps the source rate and channels, writing decoded PCM with silence or a 1 kHz tone. It emits timing and mask metadata on standard output.

```sh
./scripts/build_bench.sh
artifacts/matchbox/censor-render apple/Assets apple/Assets/Example.wav \
    artifacts/matchbox/my-preview.caf mute 500 > artifacts/matchbox/my-preview.json
```

The live worker accepts mono 16 kHz little-endian Float32 PCM. It holds a short audio queue plus the acoustic history. If an event is discovered late, the worker can change only the remaining samples. Each extension of a replacement has its own deadline. Output is the same length as input after flushing. No audio plays from these commands.

```sh
ffmpeg -v error -i apple/Assets/Example.wav -ac 1 -ar 16000 -f f32le - \
  | artifacts/matchbox/censor-stream apple/Assets beep 500 \
  | ffmpeg -v error -f f32le -ar 16000 -ac 1 -i - artifacts/matchbox/stream-example.wav
```

Use `ffmpeg -re` before `-i` to pace the producer. The pipe starts with model compilation and loading. For a long-running player, warm up once before accepting input. A worker must feed 320 samples per update on a serial queue. Keep model calls, allocation, and disk I/O off the audio render thread. See [LiveRedactor](../apple/Shared/Detector.swift) and the [pipe adapter](../apple/CLI/Stream.swift).

## What is learned

- Start with the published [NVIDIA MatchboxNet-3x1x64 v2](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/commandrecognition_en_matchboxnet3x1x64_v2/-) command model. Check the artifact hash and load every encoder tensor strictly. The [MatchboxNet paper](https://arxiv.org/abs/2004.08531) describes its time-channel separable convolutions.
- Keep 73,344 pretrained parameters, replace clip pooling and classification with a new 774-parameter frame head, and fine-tune the whole network. There are 74,118 learned parameters at inference. The optional training-only character classifier is removed.
- Extract 64 MFCCs every 10 ms using the pretrained window, Mel matrix and cosine transform. Each prediction has 109 feature frames of context. Shifting the supervised label places a controlled part of this context after the target timestamp. The app predicts two frames at a time. Past context is cached. The detector requires some of the word to be heard before it can decide.
- The deployed network averages logits over six simultaneous spectral variants of the same samples. They use three small frequency scalings and two gains. The six variants share one set of weights and add no audio lookahead. They cost extra compute. This layout and a decomposition of the wide depthwise filters made Core ML prefer the Neural Engine for most model operations on this Mac. Swift computes the final probabilities in Float32 to retain resolution near 0.995. CPU-only inference is also available.
- The gate requires sustained class confidence to start and follows a lower threshold to extend. It replaces speech without leaving the original underneath. Only the tone has a 5 ms ramp. Preserve the source timestamp for all channels and delay video equally when playback is genuinely delayed.
- Full coverage requires a correct one-to-one class match with temporal overlap **and** zero uncovered milliseconds across the labeled word interval. The evaluator separately tracks individual detections, the union of masks, leaked milliseconds, removed context, and false masks per hour of target-free material. Automatic word boundaries and silence make coverage a timing proxy. Listener review is still necessary.

## Reproduce locally

Use Python 3.11 and uv for the main stack. The Apple Silicon Qwen voice generator uses an independent Python 3.12 environment. The older sherpa-onnx prototype retains its original environment. Downloads are explicit in the preparation commands, all training and inference run locally, and no voices need to be cloned. The data preparation steps require disk and network space. The large interview waves are transferred one at a time, downsampled, and cached locally in FLAC. Do not redistribute downloaded material or research models without reviewing terms.

### Small end-to-end run

```sh
./scripts/prepare_matchbox.sh smoke
.trainenv/bin/python -m matchbox.stream apple/Assets/Example.wav \
    artifacts/matchbox/smoke-example.wav --model models/matchbox/smoke.pt
```

This intentionally small run checks the mechanics. Set `DEVICE=cpu` before the training script if Metal is unavailable. The laptop runs used Metal via PyTorch MPS. The Neural Engine is for inference. No experiment here trained a new encoder from random initialization.

### Full research run

```sh
./scripts/prepare_matchbox.sh speech
./scripts/prepare_matchbox.sh expressive
./scripts/prepare_matchbox.sh interviews
./scripts/prepare_matchbox.sh validation
./scripts/prepare_matchbox.sh teacher
```

The first stage prepares the primary synthetic training clips, human read speech, short spontaneous crops and clean narration. The expressive step uses built-in voices and style prompts. Set `MLX_PY` to reuse an installed compatible MLX Audio Python executable. The interviews stage uses CORAAL for noncommercial research. The validation step prepares additional independent evaluation recordings. The teacher step runs Wav2Vec2 on training clips only with bounded CPU batches. Both the phonetic and leveled versions use it.

The training scripts protect existing output filenames. Choose a new name with a second argument or run the steps on a fresh copy.

```sh
./scripts/train_matchbox.sh mixed
./scripts/train_matchbox.sh human
./scripts/train_matchbox.sh voices
./scripts/train_matchbox.sh short
./scripts/train_matchbox.sh field
./scripts/train_matchbox.sh phonetic
./scripts/train_matchbox.sh leveled
```

The leveled run estimates gain from the last 30 complete 20 ms blocks, including the current block. It limits gain to 0.4–12× and alters only the analysis copy. The live and full-file implementations have matching tests.

Use the same fixed validation grid for each deployment candidate. The scorer sees only the dev folders. Use a fresh output directory or archive previously generated results before repackaging.

```sh
for name in human voices short field phonetic leveled; do
    .trainenv/bin/python -m matchbox.selection "models/matchbox/$name.pt"
done
.trainenv/bin/python -m matchbox.selection --select \
    models/matchbox/human.pt models/matchbox/voices.pt models/matchbox/short.pt \
    models/matchbox/field.pt models/matchbox/phonetic.pt models/matchbox/leveled.pt
.trainenv/bin/python -m matchbox.package
.trainenv/bin/python -m matchbox.benchmark
./scripts/build_bench.sh
.trainenv/bin/python -m scripts.verify_native
.trainenv/bin/python -m scripts.verify_speech --include-clean --out artifacts/matchbox/native/all-sets.json
.trainenv/bin/python -m scripts.verify_calls
.trainenv/bin/python -m scripts.pace_native
.trainenv/bin/python -m pytest -q matchbox/tests
```

Packaging writes the chosen checkpoint and settings to `models/matchbox/detector.pt`, and replaces only the generated package and frontend matrices under `apple/Assets`. The native regression requires the command-line builds above. A different hardware or library combination may change training or synthesis numerically. The packaged model fixes this run's weights. The optional local stress cases require the two original recordings in this workspace. Recreate their manifests with `python -m matchbox.stress` in the training environment, then use `--include-local` on the benchmark. No local recordings go into the player.

For a Python-only timing check on the selected model, supply a mono 16 kHz file. The Python harness replays fixed-size blocks and can pace calls to a wall clock. It measures worker time independently from the selected audio delay.

```sh
.trainenv/bin/python -m matchbox.stream apple/Assets/Example.wav \
    artifacts/matchbox/python-example.wav --delay 500 --pace
```

### Follow-up on false alarms

The separate mining experiment uses only Atlanta training audio and the unmodified phonetic checkpoint. It proposes clips where six adjacent frames resemble a target. It skips transcript turns containing known spellings, several variants or indications of unclear speech. A missing transcript word can still make a label wrong. Treat the clips as weak training supervision. The commands below leave the player and the original selection intact.

```sh
.trainenv/bin/python -m matchbox.mine
./scripts/train_matchbox.sh mined
.trainenv/bin/python -m matchbox.selection models/matchbox/mined.pt
```

## Reviewed speech

Use permissioned recordings with independently reviewed word times. Listen to the original and label every target in each clip, including repeats. Include clean speech from the same settings. Assign all participants in a conversation to the same split, and hold out whole recording sessions. Use pseudonymous IDs. Store recordings and the manifest locally under the ignored `artifacts` directory.

Create a JSON Lines manifest with one object per clip. Times are seconds from the start of that file. The following entries illustrate the format and refer to example filenames.

```json
{"audio":"turn01.wav","split":"train","recording":"session-1","speakers":["p01","p02"],"events":[{"word":"damn","start":0.42,"end":0.73}]}
{"audio":"turn02.wav","split":"train","recording":"session-1","speakers":["p01","p02"],"events":[]}
{"audio":"turn03.wav","split":"test","recording":"session-2","speakers":["p03"],"events":[{"word":"shit","start":1.15,"end":1.44}]}
```

Use WAV or FLAC with a maximum clip length of 120 seconds for the short native benchmark. The [importer](../matchbox/reviewed.py) downmixes and resamples a separate 16 kHz copy, rejects unknown words, overlapping or invalid intervals, duplicate decoded PCM and speaker or recording leaks within a batch. Use one manifest for the whole collection. It cannot infer that two different aliases belong to the same person or that material duplicates a separate collection.

```sh
.trainenv/bin/python -m matchbox.reviewed artifacts/incoming/manifest.jsonl
.trainenv/bin/python -m matchbox.benchmark --reviewed artifacts/matchbox/reviewed
.trainenv/bin/python -m scripts.verify_speech --sets reviewed --include-clean \
    --out artifacts/matchbox/reviewed/measurement/native.json
```

The first measurement uses the bundled model. Keep a separate, unseen evaluation set for future releases. If the collection has a training split and the full research data is available, `./scripts/train_matchbox.sh reviewed` trains a separate checkpoint with the extra reviewed examples. It leaves the app unchanged. The existing development set drives policy selection. Never include private recordings in a distributable package.

## Related work

- [Raveendran’s account of an on-device TV prototype](https://ritin-raveendran.com/work/live-profanity-filter/) describes the playback integration problem and under-recognition of profanity. The follow-up [BLEEP corpus](https://huggingface.co/datasets/ritinrk/bleep) pairs spoken targets with similar-sounding words. It requires a data-use agreement and contains isolated words. No access was requested or data imported.
- [Park and colleagues on mixing synthetic and real speech](https://arxiv.org/abs/2407.18879) motivate prioritizing human speaker diversity. [Adversarial training to reduce synthetic overfitting](https://arxiv.org/abs/2408.10463) is a possible later training experiment. Neither study establishes the accuracy of real-time profanity masking.
- [Training Keyword Spotters with Limited and Synthesized Speech Data](https://arxiv.org/abs/2002.01322) motivates a future comparison using a pretrained speech embedding if the small MFCC model remains inadequate. No additional deployment model was trained for this build.

## Sources and usage boundaries

| Material | Use in this experiment |
| --- | --- |
| [Kokoro ONNX 1.1 release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.1) | Generate full sentences with token-duration labels. Separate scripts and voices by split. |
| [Qwen3-TTS 1.7B CustomVoice 4-bit](https://huggingface.co/mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit) | Generate stock-voice, style-conditioned dialogue with three training and six different evaluation voices. |
| [Lameus speech collection](https://huggingface.co/datasets/Lameus/en_spontaneous_profanity) | Common Voice excerpts split using a digest of the audio. Speakers are unknown and scripts repeat. Separately use 35 aligned speech crops from the collected-records subset only for local research. Its third-party video provenance needs a separate rights review. |
| [LibriSpeech](https://www.openslr.org/12/) by Panayotov, Chen, Povey and Khudanpur | CC BY 4.0. Split dev-clean by narrator for clean training and validation. Reserve test-clean for measurement. |
| [CORAAL](https://doi.org/10.7264/1ad5-6t35), Kendall and Farrington, 2023.06 | CC BY-NC-SA 4.0. Use the [Atlanta component](https://oraal.github.io/coraal-components) by Farrington, Kendall, Brooks, Mullen and Tacata (2020.05) only in the research training arms. Keep the Washington DC component by Kendall, Quartey, McLarty, Arnson and Josler (2018.10.06) for dev and test. |
| [CORAAL MFA-Aligned](https://lingtools.uoregon.edu/coraal/aligned/), Farrington and Kendall, 2019.06 | Released word boundaries for the DC recordings. [Audio mirror](https://huggingface.co/datasets/zsayers/CORAAL). Downmixed and resampled for local research. No audio published. |
| [Santa Barbara Corpus of Spoken American English](https://www.linguistics.ucsb.edu/research/santa-barbara-corpus-spoken-american-english), Du Bois and collaborators | Seven spoken recordings via the [SBCSAE mirror](https://huggingface.co/datasets/dklement/SBCSAE). Local evaluation only. Preserve source recordings. Excerpt references have approximate CTC boundaries. |
| [DataHive English US conversation sample](https://huggingface.co/datasets/datahiveai/en-us-conversations-sample) | CC BY 4.0 sample. Evaluate intact calls, downmixed in memory. Use supplier word timestamps. Exclude two calls with missing times. No training. |
| [Wav2Vec2 ASR Base 960H](https://docs.pytorch.org/audio/2.8.0/generated/torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.html) | Approximate word alignment and optional auxiliary supervision. Kept out of the shipped inference graph. |

The [earlier routing investigation](IOS_SYSTEM_AUDIO_EXPERIMENTS.md) and the [research journal](EXPERIMENT_JOURNAL.md) remain separate from these model measurements.
