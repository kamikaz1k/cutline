# Why Cutline Pods uses TinyASR

[Build the player](../podcasts/README.md#build-and-install) · [Listening guide](../output/pdf/cutline-listening-choices.pdf) · [Interactive comparison](https://huggingface.co/spaces/kamikaz1k/cutline) · [Six aggregate results](podcast-playback.csv)

For prerecorded English podcasts, start with **TinyASR, 3 seconds of lookahead and Bleep**. Three seconds is how far the player can read into the episode. It can do that work before the sound reaches you. There is no fixed three-second wait on every play or seek.

If you hear the start of “fine” and “fork”, both begin with the same /f/ as a word you might want to bleep. More context helps identify the word. What happens next matters just as much. TinyASR estimates the word’s start and end, so the player can leave much of the surrounding sentence alone.

## One mix, three settings

We sent the same **19 min 17 s** mix of podcast excerpts through the Build 12 Swift player on an **M1 Max Mac**. It includes 116 marked words and 120 clean clips. We scored the edits the player actually made. A cut that reached into a clean clip counted even if it only touched a few milliseconds.

| Detector and lookahead | Whole word covered | First sound allowed | Clean clips touched | Removed from clean clips | Removed overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| **TinyASR · 3 s** | 102/116 | **105/116** | **4/120** | **0.50 s** | 99.40 s |
| Nemotron · 500 ms | 83/116 | 89/116 | 9/120 | 3.42 s | 84.56 s |
| Nemotron · 3 s | 108/116 | 108/116 | 37/120 | 42.96 s | 356.04 s |

**Compared with the previous 500 ms default**, TinyASR covered 16 more words with the first sound allowed and touched five fewer clean clips. It also removed 14.84 seconds more audio overall. That total includes target speech and any surrounding audio lost to a cut.

**At equal lookahead**, Nemotron covered three more words with the first sound allowed. The price was 33 more clean clips touched and 4 min 17 s more audio removed overall. Its rule reaches back from each alert by the selected lookahead and extends 240 ms forward. At three seconds those edits can swallow several words. The [TinyASR path](../podcasts/App/TinyASR.swift) uses word times with up to 320 ms of padding on each side. We chose the setting that retained more of the conversation.

The Mac processed the mix at 10.1× playback speed with TinyASR, 16.7× with Nemotron at 500 ms and 16.4× with Nemotron at 3 s. These are single local file passes. A faster scan can still make a longer cut.

## A separate check on an iPhone 17 Pro

We used the **50.97 s** listening sample with eight marked words and four clean excerpts. Each pass returned all 815,520 stereo frames. The phone received the audio and the detector settings. We scored the edits against the word times separately on the Mac.

| Setting | Whole words covered | Clean clips touched | First processed block | Full scan |
| --- | ---: | ---: | ---: | ---: |
| TinyASR · 3 s | 8/8 | 0/4 | 270 ms | 3.54 s |
| TinyASR · 2 s | 8/8 | 0/4 | 176 ms | 4.90 s |
| Nemotron · 500 ms | 5/8 | 1/4 | 293 ms | 4.58 s |

The 2 s setting delivered the first processed block sooner. The 3 s setting needed fewer overlapping checks and finished the sample sooner. File processing time excludes network buffering and the playback queue. The short sample checks that the detector runs on the phone. Eight words are too few to estimate accuracy across shows.

## What the numbers mean

- **Whole word covered** means the cut spans the entire marked word. **First sound allowed** also counts a cut that begins by the end of the first phoneme and continues through the word. The player tries to cover the whole word. The allowance is only a scoring rule.
- **Clean clips touched** measures spillover as well as mistaken detections. A long cut can touch several clips. **Unmatched cuts** in the [CSV](podcast-playback.csv) count separate edits that overlap no marked word at all. Empty first-sound cells mean that only whole-word coverage was scored.
- **Coverage** measures the output audio. A neighboring cut can cover a word even when the detector missed it. The [live timing study](CADENCE20.md) also required the correct word class and charged processing time. Its 938 targets, isolated clips, and false-alert limits answer a different question.
- **Limits** include a short [English word list](../podcasts/App/WordCheck.swift), approximate labels and repeated use of these recordings during development. The mix joins excerpts from [NaturalVoices](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h). Results on new speakers, accents and uninterrupted episodes may differ. Explicit speech can get through.

## Try it yourself

In **Settings → Advanced**, select **TinyASR** and **3 s**. Set **Language filter** to **Bleep** or **Mute**. For a comparison, switch to **Nemotron**, choose **500 ms**, wait for the queued audio to clear, then replay the same sentence. Use **Tuned 20 ms** at **250 ms** for the shorter timing experiment. Only direct podcast audio passes through the filter. Spotify and YouTube use separate players.

The [full setup](../podcasts/README.md#prepare-a-mac) downloads the [Telegram English pack and Silero VAD](https://huggingface.co/TelegramMessenger/TinyASR) and the two [Cutline Nemotron exports](https://huggingface.co/kamikaz1k/cutline-pods). The TinyASR pair adds 40.46 MB to the existing 1.58 GB of Nemotron files. The decoder runs on the CPU. Without the pack, the iPhone build starts with Nemotron at 500 ms. Existing installations keep their saved settings.

[Build 12 device checks](../podcasts/README.md#build-12-with-tinyasr) · [Player scoring code](../podcasts/Tests/report-tinyasr.py) · [Earlier phone validation](PHONE_VALIDATION.md) · [How the streaming experiments evolved](CUTLINE_STORY.md)

With the retained test mixes, labels and reports, regenerate the aggregate table from the project root. Public checkouts include the results and scorer. The recordings, per-clip labels and raw reports stay private.

```sh
python3 -B podcasts/Tests/report-tinyasr.py artifacts/podcasts/checks/build12 \
  --export-build12 docs/podcast-playback.csv
```
