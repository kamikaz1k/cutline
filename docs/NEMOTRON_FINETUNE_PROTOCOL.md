# Fine-tuning Nemotron for a playback deadline

28 December 2026 · Planned before scoring the new systems. The previous benchmark and all of its results are known.

## Question and success rule

Does updating the pretrained streaming speech blocks recover more words **on time** at the current false-alert budget? A successful word requires a correct-class alert producing a mute that covers the end of its first phoneme through the annotated end. Without a phoneme alignment require the whole word. Keep 20 ms of playback safety, a 20 ms edit grid, a 720 ms same-class cooldown and the 80 ms model cadence. First update at 20 ms, then 100, 180 and so on. Future transcription, word boundaries and forced alignments are unavailable at decision time.

At each delay use the previous highest on-time count among the compared [main and secondary systems](EARLYBIRD_RECOVERY_TABLES.md) that did not exceed Adaptive Earlybird in either negative group. The winning comparison is fixed here. Each new method must have **no more ordinary false alerts and no more similar-sounding false alerts than that row**, counted before merging. Track unmatched positive-clip alerts separately and report whether they also stay level. A tie in counts does not prove statistical equivalence. Compare gross gains, losses, full mutes, fully audible targets, words with no matched alert and collateral audio separately.

| Delay | Reference | On time / 938 | Fully audible | Ordinary / similar | Unmatched on positives |
| --- | --- | ---: | ---: | ---: | ---: |
| 100 ms | Adaptive Earlybird | 94 | 500 | 26 / 9 | 11 |
| 250 ms | Direct second head at Adaptive limits | 589 | 293 | 31 / 15 | 18 |
| 500 ms | Staged Nemotron | 739 | 101 | 26 / 13 | 20 |

Also show the main verifier, Adaptive, staged Nemotron at every delay and more aggressive prior settings. The 110 and 599 on-time results at 100 and 250 ms incurred extra false alerts. Compare the frozen and updated encoders with exactly the same new head and the same development-selection procedure. The earlier seven [layer probes](EARLYBIRD_FEATURE_COSTS.md) used different inputs, a different head and a fixed hold. They provide further historical context.

## What gets updated

Start from the retained [Nemotron 3.5 streaming 0.6B](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) MLX conversion, using the same weights and 56-left / 0-right attention setting as in previous experiments. The frozen convolutional front end converts the 16 kHz clips to one 1,024-dimensional vector per tick on the Mac. Only those vectors, numerical targets, checks on training examples, model weights, source attribution and training code go to a single private Modal worker. These derived features can contain recognizable speech. No raw recordings, transcripts, identifiers or development or test examples go to the worker. The transcript decoder is unused.

The [trainable encoder](../detection/nemotune/encoder.py) has all 604,545,024 parameters of all 24 FastConformer blocks. The new [1,543,226 parameter classifier](../detection/nemotune/task.py) reads layers 12, 16, 20 and 24 at the current tick. Its three causal residual blocks use up to 15 ticks. Supervision combines onset age, word activity, end time, broad and short evidence windows and the last safe decision windows at 100, 250 and 500 ms. Give clean soundalikes 1.75 times the example weight. Use all 30,768 training clips with 8,268 timed occurrences, no teacher, no synthetic positives and no future speech as an input.

Train the head with a frozen encoder for five epochs. Continue the frozen control to epoch 12. Rewind to the saved epoch-five head and optimizer. Continue with gradients through the entire speech stack for seven epochs. Use the same clip batches, classifier learning rate, seed and dropout schedule in the two continuations. Restrict checkpoint choices to total epochs 8 and 12 for both. The three groups of eight speech blocks have peak learning rates 5e−6, 1.2e−5 and 1.8e−5 in order. The head peaks at 0.0014. Check numerical agreement before fitting and actual parameter changes after export.

## Choosing a decision rule

Use only the 9,196 development clips to select checkpoint, evidence windows, class adjustment, endpoint and threshold. Choose a primary rule with a safety margin in both groups to allow for sampling variation. Separately show stricter and less restrictive preselected settings to characterize sensitivity. Use the same rule family for the frozen and tuned models. Never choose a threshold from test scores.

| Delay | Strict | Primary | Previous matched | Adaptive limits |
| --- | ---: | ---: | ---: | ---: |
| 100 ms | 9 / 3 | 14 / 5 | 20 / 8 | 20 / 8 |
| 250 ms | 9 / 4 | 16 / 8 | 20 / 9 | 20 / 15 |
| 500 ms | 9 / 4 | 14 / 7 | 20 / 9 | 20 / 16 |

Rank on-time and full coverage highly, with costs for completely audible words, residual speech beyond the first sound, unmatched detections on positives and excess muting. Apply the previous convention for matching, rounding, and serial queueing. The main timing scenario charges the archived full-precision Nemotron path for the same 710,968 inputs plus a 1 ms head allowance. It permits direct comparison with the earlier layer study. Record a common 8 ms scenario and measure the actual new implementation on uninterrupted audio separately. Label the scenarios clearly. Mac service time is distinct from the requested playback delay and from native phone latency.

After locking, replay the same 10,610 test clips with 938 timed targets. Report paired differences by linked recording/speaker group and review the same uninterrupted excerpt stream. The data are reused, automatically aligned, and limited to five English classes. This is an exploratory benchmark. Confirm future release decisions on new episodes with manually checked word and first-sound timing.
