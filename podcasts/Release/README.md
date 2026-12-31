---
license: other
license_name: nvidia-open-model-license
license_link: https://huggingface.co/kamikaz1k/cutline-pods/blob/main/NVIDIA-License.txt
base_model: mlx-community/nemotron-3.5-asr-streaming-0.6b
language:
- en
pipeline_tag: audio-classification
tags:
- ios
- metal
- nemotron
- streaming
- speech
inference: false
---

# Cutline Pods · Nemotron detectors for iPhone

**Building the recommended podcast player?** Start with **Telegram TinyASR · 3 s · Bleep**. The [iPhone setup](https://github.com/kamikaz1k/cutline/blob/master/podcasts/README.md#prepare-a-mac) downloads [TinyASR and Silero VAD directly from Telegram](https://huggingface.co/TelegramMessenger/TinyASR) and the **two Nemotron detectors hosted here**. The app runs all speech processing locally.

## Why TinyASR for podcasts?

A recorded episode lets the player read ahead and place cuts around individual words. We tested the same 19-minute mix of English podcast excerpts through the Build 12 Swift player on an M1 Max Mac. The first sound of a word could pass. Even a brief edit on a clean clip counted.

| Player setting | Words covered / 116 | Clean clips touched / 120 | Audio lost on clean clips |
| --- | ---: | ---: | ---: |
| **TinyASR · 3 s** | **105** | **4** | **0.50 s** |
| Nemotron · 500 ms | 89 | 9 | 3.42 s |
| Nemotron · 3 s | 108 | 37 | 42.96 s |

TinyASR hid 102 words completely. At equal preview Nemotron covered three more words with the first sound allowed, but reached into 33 more clean clips. On a separate 51-second iPhone 17 Pro sample, TinyASR covered eight whole words and touched none of four clean excerpts. The tests used familiar material. See the [playback report](https://github.com/kamikaz1k/cutline/blob/master/docs/PODCAST_PLAYBACK.md) and [interactive comparison](https://huggingface.co/spaces/kamikaz1k/cutline).

## Get the app models

Use an Apple silicon Mac with Xcode 26, Git, curl, Python 3.9 or later and stable Rust managed by [rustup](https://rustup.rs/). No Hugging Face sign-in is needed.

```sh
git clone https://github.com/kamikaz1k/cutline.git
cd cutline
rustup target add aarch64-apple-ios --toolchain stable
podcasts/Scripts/prepare-pods.sh
open podcasts/CutlinePods.xcodeproj
```

The helper verifies the model files, builds the [TinyASR decoder](https://github.com/dkaraush/tinyasr) and prepares the Spotify SDK. The Telegram pack and VAD add 40.46 MB unpacked to about 1.58 GB of Nemotron files. Follow the [signing instructions](https://github.com/kamikaz1k/cutline/blob/master/podcasts/README.md#run-on-an-iphone). The app bundles these files. Existing listeners can select TinyASR under **Settings → Advanced**.

To download only the two exports in this repository, run `podcasts/Scripts/prepare-models.sh --restore` from the project root. It checks the sizes and SHA-256 hashes and installs the files under `artifacts/podcasts/paired/`. In a build without TinyASR, the default is **Nemotron · 500 ms**. Each Metal binary needs its matching JSON map and decision rules.

| Player option | Files | How it decides |
| --- | --- | --- |
| Nemotron | `NemoStream.bin` and `NemoStream.json` (399 MB) | 4-bit weights, acoustic classifier, a second check 240 ms later and a streaming transcript check |
| Tuned 20 ms | `NemoRapid.bin` and `NemoRapid.json` (1.18 GB) | FP16 encoder with all 24 speech layers fine-tuned and four staggered input phases for early classification |

## When audio arrives live

For short deadlines, Tuned 20 ms can decide every 20 ms. Its suggested preview is 250 ms. TinyASR exceeded the live false-alert limits at all three delays. The [timing study](https://huggingface.co/spaces/kamikaz1k/cutline) scored 938 marked words under simulated real-time deadlines. A hit had to match the word class and cover the rest of the word after the first phoneme. Eight words without a boundary required complete coverage. The calculation includes processing time and a 10 ms edit grid.

| Lookahead | Nemotron on time | Tuned 20 ms on time |
| --- | ---: | ---: |
| 100 ms | 10 / 938 | **156 / 938** |
| 250 ms | 412 / 938 | **602 / 938** |
| 500 ms | **741 / 938** | 700 / 938 |

These are research measurements on a reused evaluation set. They do not guarantee performance on a new show, accent or device. At 100 ms even the better detector misses most targets. Both can cut clean speech, leave an audible opening or miss a word entirely. Only five English word classes were evaluated. Use this for listening experiments, never as the sole safeguard for sensitive audiences.

## Sources and terms

Cutline adapted [NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) from [ARahim3’s MLX conversion](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b/tree/e550040c0478027ed679b2b6b0d055502c103663). The [20 ms experiment](https://github.com/kamikaz1k/cutline/blob/master/docs/CADENCE20_PROTOCOL.md) used 30,768 [NaturalVoices VC 870 h](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h) training excerpts with 8,268 timed target occurrences. See the [recording credits](https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv). This release contains inference files and documentation only.

The two Nemotron exports here are licensed by NVIDIA Corporation under the NVIDIA Open Model License. The separately downloaded TinyASR and Silero components have their own upstream terms. See [the license](NVIDIA-License.txt), [attribution and changes](Notice.txt) and [file checksums](manifest.json). Keep the license and notice with the files when redistributing.
