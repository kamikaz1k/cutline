---
title: Cutline · TinyASR for podcasts
emoji: 🎚️
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
short_description: Compare podcast edits with TinyASR and Nemotron on iPhone
---

# Cutline Pods

The Cutline iPhone player can hear a few seconds of a recorded podcast before you do. **TinyASR with a 3 s preview** gave us the best balance of missed words and interruptions in clean speech. The player runs locally and uses the word timings to place bleeps or mutes.

[Build the app](https://github.com/kamikaz1k/cutline/blob/master/podcasts/README.md#prepare-a-mac) · [Playback results](https://github.com/kamikaz1k/cutline/blob/master/docs/PODCAST_PLAYBACK.md) · [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) · [Cutline Nemotron exports](https://huggingface.co/kamikaz1k/cutline-pods)

## Why we chose TinyASR

On the same 19-minute podcast mix through the Swift player on an M1 Max Mac, TinyASR covered **105 of 116** marked words with the first sound allowed and touched **4 of 120** clean clips. The former 500 ms Nemotron default covered 89 and touched 9. With the same 3 s preview, Nemotron covered 108 but touched 37. Switching to whole-word scoring in the Space shows how much the opening sound matters.

We also ran the app on an iPhone 17 Pro. TinyASR covered all eight words and left all four clean clips intact on a separate 51-second sample. These recordings were reused during development. The filter can miss explicit words or interrupt unrelated speech on a new show.

## What if the audio is live?

A live detector has to wait for each sample. TinyASR exceeded the original false-alert limits at every tested live delay. Explore the earlier streaming study separately at **100, 250 and 500 ms**. Select **100 ms**, **Primary** and **Previous best**, then **Every fourth decision** to isolate how often the detector gets to act.

## Files

- The [Build 12 playback CSV](https://github.com/kamikaz1k/cutline/blob/master/docs/podcast-playback.csv) contains the three Mac passes and the three iPhone checks.
- [aggregate.csv](../../output/cutline-huggingface/space/aggregate.csv) contains 66 rows from the original live timing study.
- [checks.csv](../../output/cutline-huggingface/space/checks.csv) contains 166 rows for uninterrupted playback and shifted clips in that study.
- [metric.py](metric.py) scores timed words and live alerts with Python 3.10 or later using only the standard library.
- [Methods and data dictionary](../../output/cutline-huggingface/space/METHODS.md) explains the difference between output coverage, false alerts and deadlines.

Open `index.html` offline or use this Space. It displays aggregate results in your browser. No inference service, recordings, per-clip annotations, model tensors or training data are included.

## Credits

We used [NaturalVoices](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h), [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) with its [native decoder](https://github.com/dkaraush/tinyasr), [Earlybird-29M](https://huggingface.co/sahilmahendrakar/Earlybird-29M) and the [MLX conversion](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b) of [NVIDIA Nemotron 3.5 ASR](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b). These results measure Cutline’s own English filters.
