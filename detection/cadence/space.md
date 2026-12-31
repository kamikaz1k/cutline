---
title: Cutline · Can we catch a word in time?
emoji: 🎚️
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
short_description: Compare detection at 100, 250 and 500 ms of playback delay
---

# Cutline

What happens when a streaming profanity detector gets four chances to act for every one it used to have? Explore three playback delays, two levels of mute precision and two independently counted kinds of false alerts. All values come from prior experiments. The page runs in your browser with no inference service.

Open `index.html` offline or use the Space. Choose **100 ms**, **Primary** and **Previous best** to reproduce the leading comparison. Then switch to **Every fourth decision** to isolate the opportunities to act while keeping the classifier, thresholds and smoothing history fixed.

## Files

- [aggregate.csv](../../output/cutline-huggingface/space/aggregate.csv) contains 66 rows from the locked clip comparison.
- [checks.csv](../../output/cutline-huggingface/space/checks.csv) contains 166 aggregate rows for the uninterrupted replay and the four recording offsets.
- [metric.py](metric.py) scores a list of timestamped words and alert decisions with Python 3.10 or later. It uses only the standard library.
- [Methods and data dictionary](../../output/cutline-huggingface/space/METHODS.md) describes labels, controls, timing assumptions, limits and the difference between a matched alert and a successful edit.

These files contain aggregate results, a worked numerical example and scoring code. Audio, individual annotations, model tensors and training inputs are excluded. This is a research comparison of a limited English vocabulary. It cannot certify that a recording is free of profanity.

## Starting points

We used the [NaturalVoices speech release](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h), the [Earlybird-29M release](https://huggingface.co/sahilmahendrakar/Earlybird-29M) and the [MLX conversion](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b) of [NVIDIA’s Nemotron 3.5 streaming ASR model](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b). This experiment measures custom classifiers, edits and timing decisions. Its figures do not describe the general performance of those releases.
