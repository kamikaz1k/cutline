# E13 · How much of Nemotron do we need?

29 December 2026 · [Prior controls](EARLYBIRD_DISTILL_PROTOCOL.md) · [Research plan](RESEARCH_IDEAS.md)

## Locked question

Can a student equal the on-time count of the best previous system without raising either control count? Separately flag the existing 95% retention milestone, rounded up. A compressed candidate needs both control checks even for that lesser milestone. Report the smallest passing model per delay and whether any single package qualifies at all three. Report failures too. Fewer false alerts in one group cannot offset extra alerts in the other.

| Lookahead | Reference | Match / 938 | 95% floor | Ordinary limit | Soundalike limit |
| --- | --- | ---: | ---: | ---: | ---: |
| 100 ms | Tuned 20 ms | 156 | 149 | 24 | 4 |
| 250 ms | Tuned 20 ms | 602 | 572 | 21 | 5 |
| 500 ms | Original staged with text | 741 | 704 | 26 | 13 |

Use the same 10,610 podcast clips, automatic word and first phoneme boundaries, 10.36 hours of ordinary speech and 1.88 hours of soundalikes. Require a matching class and mute coverage from the end of the first sound through the end of the word. Require the full word when that first boundary is missing. Count alerts before merging. Also report full mutes, untouched words and unmatched alerts on positive clips. Those extra alerts are a separate diagnostic. Controls gate the main comparison. This is a familiar benchmark, with repeated experiments on the same 34 speaker groups. One seed and several sizes make this exploratory.

## Four students on one GPU

Retain the first 16, 12, 8 or 6 original pretrained FastConformer blocks and remove the decoder. The same frozen acoustic front end produces a 1,024-dimensional vector every 20 ms. For 16, 12, 8 and 6 respectively the first 6, 4, 3 and 2 blocks keep four independent histories. The remaining blocks see only the phase at 20, 100, 180 ms and so on. The classifier reads the current fast features and four completed slow layers. Each depth has a single score stream serving all three delays. Depth and the number of fast blocks vary together.

Use the 30,768 training clips, 8,268 timed occurrences, 15 label tasks and time-aligned acoustic scores from both teachers. The 20 ms teacher supervises all 15 tasks. Original supervises ages 3–5, 6–8 and 9–11 updates on matching ticks only. No future score, transcript or decoder supervision. Optimize the existing weighted label loss plus 0.5 times the mean of the two temperature-1.6 teacher divergences. Keep initialization and clip order seeds fixed across sizes. After five classifier epochs, jointly update every retained speech block and the classifier for seven epochs. Check gradient presence and changes in the exported weights for each block. Save after three and seven joint epochs. A future labels-only experiment would be needed to isolate the teachers' contribution.

Only numerical training inputs, labels, teacher scores, public weights and the minimum worker code enter the private volume or image. One GPU at a time. Keep all evaluation local and verify local checkpoints before removing the temporary volume. Save full-precision training exports and judge deployable sizes from actual inference files including front end and classifier.

## Evaluation order

1. Export both checkpoints with 4-bit group-64 dense encoder weights, the same compression family as Original. Keep other weights at their saved inference precision. Verify the independent loader, causal prefixes and the temporal classifier. Quantized scores determine the headline comparison. If evaluated, FP16 is a separate diagnostic with its own development lock.
2. On the 9,196 development clips alone, select per depth, delay and sensitivity using the existing 20 ms policy family, smoothing, penalties, fixed and adaptive extensions and development ranking. Choose between epochs 8 and 12. The main development caps, ordinary and similar, are 14/5, 16/6 and 14/7 in increasing delay order. Predeclare stricter 9/3, 10/4, 9/4 and conservative 7/1, 8/2, 7/3 alternatives. Report these separately. The primary table stays fixed even when a stricter rule does better. Record one preferred depth per delay using development ranking before test.
3. Seal the configurations and file hashes before test inference. Use the same modeled 16 ms full update and 8 ms light update as the full 20 ms Nemotron, with 20 ms safety and 10 ms edits. Preserve the incumbents' original playback clocks. As a sensitivity check, give each system the same 8 ms compute charge and 20 ms safety. Separate actual speed tests from these timing assumptions. Include speaker-group paired comparisons, gains and losses.
4. Mark the measured size of a single trained checkpoint separately from any multi-checkpoint set. A qualifying checkpoint must be the same for all three delays to count as one package. Never count the teachers in the deployment path. No test-driven retuning. Any listening or continuous-speech checks are secondary.
