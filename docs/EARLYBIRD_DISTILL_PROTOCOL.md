# Which detector belongs on the phone?

Set on 29 December 2026, before fitting or scoring E02. Existing clip results, transcript inventories and the iPhone 17 Pro playback check were known. [Experiment list](RESEARCH_IDEAS.md) · [original benchmark](CADENCE20.md) · [device evidence](../podcasts/Tuned.md#on-the-iphone-17-pro)

## Decision

For each of 100, 250 and 500 ms, compare timely mutes with the first sound allowed. Keep the [two Nemotrons](../podcasts/Tuned.md) already demonstrated on the iPhone 17 Pro in contention. A 20–40 MB file is the compact research target. File size, measured processing time per audio second and actual phone feasibility are separate. Check the previous 24.3 MB Earlybird with a direct second classifier at 500 ms. Its existing 100 and 250 ms settings exceed one or both limits.

| Lookahead | Incumbent | Timely of 938 | 95% retained | Ordinary ceiling | Soundalike ceiling | Unmatched on target clips |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 100 ms | Tuned 20 ms | 156 | 149 | 24 | 4 | 11 |
| 250 ms | Tuned 20 ms | 602 | 572 | 21 | 5 | 13 |
| 500 ms | Original staged with spelling | 741 | 704 | 26 | 13 | 20 |

A candidate qualifies for the compact milestone if both false-alert counts meet the limits and it reaches the rounded 95% count on the familiar benchmark. Flag any excess unmatched alerts separately. Give the accuracy recommendation to the strongest credible option, weighing completely audible misses, unwanted cuts, start sensitivity and new speech. Do not call a small lead a reliable improvement if its uncertainty spans zero. No candidate earns a device speed claim from its parameter count.

## E02, one controlled comparison

Use the 30,768 training clips only, with 8,268 timed occurrences. Validate every feature shard against the pinned training manifest, sorted lengths, class labels, times, clip types, recording IDs and teacher fingerprints. The six target spellings map to five classes. All teacher generation and all validation stay on the Mac. The remote worker receives numerical training arrays, the existing speech weights and the allowlisted training code only. Keep original inputs, exports, digests and progress logs locally.

Use Earlybird run 5, a fixed acoustic front end, six transformer blocks and a new 256-wide temporal classifier. A tick adds exactly 320 samples at 16 kHz. The provisional states of the current prefix never enter the next tick as committed history. Local scales cover 32 channels at the same instant. Normalize detector inputs on training features only. Each run starts from identical weights and sees the same shuffled batches. Fit the classifier for four passes over the training set, then update all six transformer blocks with it for two passes. Save both stages. Frozen and jointly tuned exports use identical inference code.

| Run | Extra supervision beyond timed labels |
| --- | --- |
| Labels | None. This controls for the new 20 ms architecture and training schedule. |
| Original | The staged system’s three acoustic margins at the exact 20, 100, 180 ms and subsequent 80 ms ticks. Its spelling fallback and future decisions never supervise earlier ticks. |
| Rapid | The twenty-millisecond Nemotron fine-tune at its previously selected epoch eight, across all 15 timing tasks. |
| Both | Equal average of those two soft losses. |
| Features | Same two losses plus prediction of intermediate teacher states. The two projection layers are discarded on export. |

All runs keep the same hard-label loss. The soft term adds 0.40 times temperature-scaled KL at temperature 1.6. The feature arm also adds 0.018 times the mean cosine distance. Each teacher observes only speech available at that tick. Compare score-only distillation with labels first. Compare the last two rows to isolate the effect of extra feature targets. One seed allows a paired engineering comparison, with no claim about seed variability.

## Freeze before evaluation

Reuse the 9,196 development clips with 764 target words. Choose a checkpoint and rule per variant and delay on development audio alone. Use the existing score combinations, smoothing, class penalties, fixed and extending cuts, 720 ms per-class cooldown and [development objective](../detection/nemotune/calibration.py). Use the 10 ms edit grid and keep 20 ms playback safety. The homogeneous Earlybird path gets 8 ms service per 20 ms input during selection. Check slower operation and real sequential service separately. Apply both alert ceilings independently.

| Lookahead | Development primary ordinary / soundalike | Conservative check |
| --- | ---: | ---: |
| 100 ms | 14 / 5 | 9 / 3 |
| 250 ms | 16 / 6 | 10 / 4 |
| 500 ms | 14 / 7 | 9 / 4 |

Take the highest-ranked primary rule per delay into the final comparison. Freeze the labels-only control and all five development winners for the ablation. Freeze the conservative rule per variant as a sensitivity check. Record hashes of the settings, program, weights and development scores. Do not re-fit, tune thresholds, or change the primary rule using the test speech. Use the original 10,610-clip test as a historical benchmark. Count one matching alert for at most one word. Require its edit to cover the end of the first phoneme through the end of the word. Missing phone timing requires full coverage. Include whole-word coverage, fully audible misses, unrelated alerts and excess cut time. Count false alerts before merging. A stricter alternative is a sensitivity result.

## E01, fresh speech after selection

Reserve source audio before examining detector outputs. Verify exact waveforms against earlier manifests. Use the same PCM, clocks, masks and reference boundaries across models. Keep separate results for these sources.

- **Unseen podcast material.** From the [NaturalVoices speech release](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h) and its [recording tags](https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv), use the public-domain-tagged episode IDs absent from the original selection. The four with independent speaker groups and in-vocabulary positives have 22 transcript matches. Keep other unused episodes without group links in a separate exploratory stratum. Sample clean ordinary speech and clean soundalikes from unused, unlinked-to-training groups. Use no model score for selection. Preserve tags and hashes. These recordings are distributed as segments, so label joined excerpts as such.
- **Uninterrupted speech.** The Agentic Data Company’s [Open Yap 1K sample](https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k/tree/b4b4a69af6ede56b387487bfc1404216e21a1748) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep all 16 simultaneous conversations, mix both sides to mono and resample to 16 kHz. Use word labels and timing from the provider plus independent local alignment. Keep all six exact spellings. This is spontaneous conversation with repeated speakers and few matches. It is a check on sustained listening, not a representative sample of explicit podcasts.
- **Stability.** Vary the start phase by 0, 20, 40 and 60 ms on the fresh podcast targets. Keep all copies of the same source together. Report the fraction caught at every start and changes in false alerts.

At a minimum compare both deployed teachers and the development-selected compact candidate for each delay. Keep the original staged acoustic detector and its spelling fallback distinguishable. Evaluate timely paired hits, audible escapes, clean false alerts per hour separately for ordinary speech and soundalikes, and extra cut duration. Resample by independent source group when possible and describe concentration in the largest group. A zero observed difference is inconclusive on small samples. These automatic speech alignments support a provisional choice. Human listening and an extended device power test remain separate requirements for release claims.
