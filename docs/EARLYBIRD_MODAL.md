# How fast was Modal?

The **NVIDIA A10 finished the first 1,000 training batches 23.24× faster** than the historical Mac run. Using the Mac's average across all 12 epochs gives **19.45×**. For planning repeated classifier experiments I would budget around 20× the training throughput, plus data transfer and verification.

Numbered notes give [local file paths](LOCAL_DEMOS.md#research-files) for the original research Mac.

| Measurement | Mac, PyTorch MPS | Modal, NVIDIA A10 |
| --- | ---: | ---: |
| First epoch, 500 batches | 45.627 s | 2.083 s |
| Second epoch, 500 batches | 42.970 s | 1.730 s |
| Total | 88.597 s | 3.813 s |
| Average batch over those epochs | 88.60 ms | 3.81 ms |
| Batches per second | 11.29 | 262.26 |

This comparison uses run 4[^file-1] and its training history[^file-2] alongside the two disposable passes[^file-3] at the start of the Modal job. The original 674,928-parameter classifier, inputs, two clock views, 500 grouped batches per epoch, seed, loss and 12-epoch optimizer schedule match. The timing weights never supplied observations or initialization for the other models. The [measurement code](../detection/recovery/report.py) reads only training seconds. The longer Mac comparison uses 444.94 training seconds over 6,000 batches, with just the first two epochs measured on the A10.

The Mac read shards as it trained and deliberately yielded for 3 ms per batch to leave room for other work. The A10 staged the training arrays in GPU memory. Thus the comparison includes the different data pipelines and scheduling. It excludes validation, upload, initialization, checkpoint writes and local playback. I did not repeat training on the Mac. The separate T4 check used generated inputs and a different network. We have no comparable A10 timing for adapting the full speech encoder.

## What elapsed during this experiment

| Job | First transfer | Worker loading | Worker runtime including loading | Job wall time including startup | Training batches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Three excluded folds and five verifier variants | 5.633 GB in 375.65 s | 56.91 s | 245.31 s | 256.78 s | 43,491 + 1,000 timing |
| Seven feature probes | 2.887 GB in 298.05 s | 64.20 s | 252.35 s | 260.44 s | 42,000 |

Each of the five new verifier heads needed **25.26–25.94 s** of optimizer time for all 12 epochs. They differ from the matched timing classifier. The two primary jobs ran sequentially with one A10 each. The additional layer pack reused the first job's inputs and out-of-fold scores. See the main transfer[^file-4] and worker[^file-5] receipts and the layer transfer[^file-6] and worker[^file-7] receipts. Queueing the first hardware check, building images, transferring results and preparing inputs locally are outside these timings.

For scale, using the two-epoch A10 rate for a 12-epoch run gives about 23 s of training. The estimate rises to about 467 s if it alone bears the first 376 s upload, 57 s of loading and 11 s of other startup. A single new fit could take about as long as the earlier 445 s Mac training loop. Running several configurations together amortizes this cost. Only one upload is needed within an experiment.

## Cost and retention

The [Modal billing report](https://modal.com/docs/reference/cli/billing) for the four Cutline app IDs in the 19:00 UTC interval on December 28, 2026 listed these amounts. These are reported usage costs, before any account credits. Future pricing or ancillary charges may differ.

| App | USD |
| --- | ---: |
| First hardware check, canceled while pending | 0.00236204 |
| Successful preflight | 0.00301749 |
| Recovery training | 0.07693289 |
| Layer study | 0.07878224 |
| **Combined** | **0.16109466** |

Only numerical features and labels from the training split went to the private worker. They retain speech information and should be protected accordingly. All development and test material stayed on the Mac. All four apps have stopped. The 252 original training-pack files and 45 returned files were checked against local hashes and the cloud listing before removing the temporary volume. The six-hour CLI profile was removed from the Mac. The full local inputs, exact worker archives, checkpoints, out-of-fold predictions, measurements and test caches remain reusable. A new cloud job would need a fresh sign-in and upload. Local replay needs neither.

## Inference is a separate measurement

On the 51-second podcast mix, the combined detector processed a block in a median of 3.90, 3.66 and 3.03 ms for the 100, 250 and 500 ms profiles. The respective P95s were 8.43, 8.40 and 5.40 ms. All 2,028 updates met the 80 ms cadence. This was a warmed, faster-than-real-time one-block-at-a-time check[^file-8] during other Mac work. It compares every alert and its input tick against a separate feature replay. The measured interval includes the speech model and both classifier stages. It excludes PCM I/O, playback scheduling and the device speaker. These short runs do not resolve speed differences between profiles. Speech still has to arrive before the alert can fire.

[^file-1]: Research Mac · `artifacts/detection/earlybird-pilot/run-04/settings.json`
[^file-2]: Research Mac · `artifacts/detection/earlybird-pilot/run-04/history.json`
[^file-3]: Research Mac · `artifacts/detection/earlybird-recovery/work-ebd8ef878c6d/timing.json`
[^file-4]: Research Mac · `artifacts/detection/earlybird-recovery/transfer.json`
[^file-5]: Research Mac · `artifacts/detection/earlybird-recovery/training.json`
[^file-6]: Research Mac · `artifacts/detection/earlybird-recovery/probe/transfer.json`
[^file-7]: Research Mac · `artifacts/detection/earlybird-recovery/probe/training.json`
[^file-8]: Research Mac · `artifacts/detection/earlybird-recovery/stream-test.json`
