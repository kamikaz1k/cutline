# Cutline for iPhone

For the current **TinyASR · 3 s** podcast player, see [Cutline Pods](../podcasts/README.md#prepare-a-mac) and [the listening comparison](../docs/PODCAST_PLAYBACK.md). This guide covers the earlier experiment.

Cutline compares the original and filtered versions of a local audio file. The project includes the trained Core ML model, its analysis matrices and a synthetic example. The app runs offline. **Both versions contain explicit language.** This is a listening experiment with frequent misses.

## Run

1. Open [Cutline.xcodeproj](Cutline.xcodeproj) in Xcode and select the Cutline scheme. The deployment target is iOS 17.4. No Python environment, cloud account for inference or model download is required.
2. Use an iPhone simulator to inspect the interface. On a personal phone, select a signing team and a unique bundle ID in Xcode if needed. For timings use a Release build on the phone.
3. Press Play and switch between Original and Filtered. Try 500 ms and 750 ms and compare the beginning of the cut around 8.65 seconds. Open a short audio file with the folder button to try another recording.
4. Expand Run details to see timing, Core ML placement and jump points. Try CPU only on the same file. The [compute plan](https://developer.apple.com/documentation/coreml/mlcomputeplandeviceusage) estimates placement. Use Instruments on the actual phone to measure execution and energy.

The app analyzes a file in 20 ms steps before playback. The delay setting limits how far back it can replace audio. This build cannot intercept other apps. The same [Swift detector and live queue](Shared/Detector.swift) can process continuous 16 kHz mono Float32 PCM from a cooperating source. Run them on a serial worker with buffering outside the audio callback.

## Known limits

The six English target spellings share five acoustic classes. At 500 ms the selected model fully covered 2 of the 5 words in the example, 15 of 172 target words in held-out interviews and none of 16 marked words in a separate full-call sample. A bleep covers the entire mix for its duration. Switching on Reduce false alarms increases the number of missed words.

The app launched in the iPhone 17 Pro simulator. An unsigned device build compiled. The Mac completed a paced stream, with 3 of 3,000 updates taking longer than 20 ms. Performance, power and actual Neural Engine placement on a physical iPhone remain untested.

## Research use

This local build uses a fine-tuned [NVIDIA MatchboxNet encoder](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/commandrecognition_en_matchboxnet3x1x64_v2/-) and a new frame classifier. The example uses stock Kokoro and Qwen3-TTS voices. No human recordings are bundled.

Training included the Atlanta component of [CORAAL](https://doi.org/10.7264/1ad5-6t35) by Farrington, Kendall, Brooks, Mullen and Tacata, 2020.05. The data was resampled, segmented, aligned and augmented. The [project terms](https://oraal.github.io/coraal) specify [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Training also used [LibriSpeech](https://www.openslr.org/12/) by Panayotov, Chen, Povey and Khudanpur, CC BY 4.0, and [Lameus speech examples](https://huggingface.co/datasets/Lameus/en_spontaneous_profanity) with third-party source material. Keep this checkpoint for local noncommercial research. Review all source rights before reuse or distribution.
