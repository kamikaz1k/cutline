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

# Cutline Pods

Two on-device English profanity detectors for the [Cutline Pods iPhone player](https://github.com/kamikaz1k/cutline/tree/master/podcasts). Each reads a stream of speech and marks spans to bleep or mute. The player applies the edits to the original recording.

**Start with Nemotron at 500 ms** for podcasts. For less lookahead, try **Tuned 20 ms at 250 ms** on the same passage. The 20 ms in its name is how often it can decide. Lookahead is how much future audio it can use.

## Get the models

On a Mac with Git, Python 3 and curl, run the following in Terminal.

```sh
git clone https://github.com/kamikaz1k/cutline.git
cd cutline
podcasts/Scripts/prepare-models.sh --restore
```

The script downloads about 1.58 GB without a Hugging Face account, checks file sizes and SHA-256 hashes and installs the files under `artifacts/podcasts/paired/`. Follow the [iPhone setup instructions](https://github.com/kamikaz1k/cutline/blob/master/podcasts/README.md) for Xcode, signing and installation. All inference runs locally. These files use Cutline's custom Metal runtime. Each binary needs its matching JSON tensor map and decision rules.

| Player option | Files | How it decides |
| --- | --- | --- |
| Nemotron | `NemoStream.bin` and `NemoStream.json` (399 MB) | 4-bit weights, acoustic classifier, a second check 240 ms later and a streaming transcript check |
| Tuned 20 ms | `NemoRapid.bin` and `NemoRapid.json` (1.18 GB) | FP16 encoder with all 24 speech layers fine-tuned and four staggered input phases for early classification |

## What the timing buys

The [timing study](https://huggingface.co/spaces/kamikaz1k/cutline) scored 938 marked words under simulated real-time deadlines. A hit had to match the word class and cover the rest of the word after the first phoneme. Eight words without a boundary required complete coverage. The calculation includes processing time and a 10 ms edit grid.

| Lookahead | Nemotron on time | Tuned 20 ms on time |
| --- | ---: | ---: |
| 100 ms | 10 / 938 | **156 / 938** |
| 250 ms | 412 / 938 | **602 / 938** |
| 500 ms | **741 / 938** | 700 / 938 |

A prerecorded episode can be processed ahead of playback. The [player results and false cuts](https://github.com/kamikaz1k/cutline/blob/master/podcasts/Tuned.md) cover that setting separately. These are research measurements on a reused evaluation set. They do not guarantee performance on a new show, accent or device. At 100 ms even the better detector misses most targets. Both can cut clean speech, leave an audible opening or miss a word entirely. Only five English word classes were evaluated. Use this for listening experiments, never as the sole safeguard for sensitive audiences.

## Sources and terms

Cutline adapted [NVIDIA Nemotron 3.5 ASR Streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) from [ARahim3’s MLX conversion](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b/tree/e550040c0478027ed679b2b6b0d055502c103663). The [20 ms experiment](https://github.com/kamikaz1k/cutline/blob/master/docs/CADENCE20_PROTOCOL.md) used 30,768 [NaturalVoices VC 870 h](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h) training excerpts with 8,268 timed target occurrences. See the [recording credits](https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv). This release contains inference files and documentation only.

Licensed by NVIDIA Corporation under the NVIDIA Open Model License. See [the license](NVIDIA-License.txt), [attribution and changes](Notice.txt) and [file checksums](manifest.json). Keep the license and notice with the files when redistributing.
