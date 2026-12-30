# Can the existing Earlybird meet the new alert limits?

29 December 2026 · Supplement to [phone validation](PHONE_VALIDATION.md) · [Original recovery study](EARLYBIRD_RECOVERY.md)

The existing compact detector exceeded at least one newer false-alert ceiling at 100 and 250 ms. Its 500 ms setting passed both ceilings but trailed the larger detector on coverage. Those results and the current phone reference results are known. This is a follow-up diagnostic of a frozen classifier, outside the primary [distillation experiment](EARLYBIRD_DISTILL_PROTOCOL.md). It changes no model weights, edits or settings from that experiment.

## Fixed before scoring new cutoffs

Use the recovery study’s existing direct second classifier with its previously selected matched settings at each delay. Keep the exact original Earlybird encoder, head, second classifier, score combination, smoothing, five-class bias, 720 ms same-class lockout, timing and adaptive endings. Reproduce the original numbers before reporting any changes. Change only the threshold for an alert.

| Delay | Existing second classifier | Development primary | Development strict | Historical ceilings | Historical minimum |
| --- | --- | ---: | ---: | ---: | ---: |
| 100 ms | direct-06 | 14 / 5 | 9 / 3 | 24 / 4 | 149 of 938 |
| 250 ms | direct-12 | 16 / 6 | 10 / 4 | 21 / 5 | 572 of 938 |
| 500 ms | direct-06 | 14 / 7 | 9 / 4 | 26 / 13 | 704 of 938 |

Read each pair as ordinary / soundalike alerts. Use development controls only. For each group, count alerts under the existing rule. If a count exceeds its limit, raise the score cutoff using the original event-level boundary procedure, which picks the midpoint between distinct scores when the lower one would violate the limit. Retain the stricter of the two group cutoffs and the original threshold. Verify both counts. Neither positive clips nor target timing influence the cutoff. Lock the primary and strict settings at all three delays before the historical replay. Keep the strict result as a sensitivity check, including when it beats the primary.

Use the stored inference costs and backlog, 20 ms safety and 10 ms start grid on the original 10,610 clips. Count timely matches allowing the first phoneme, whole words, fully audible misses, both raw control counts and excess alerts on target clips. Confirm timing and alert identity against the original frozen run. Keep every result. Do not retry using a test-derived threshold. The earlier benchmark is familiar and cannot establish generalization.

Only a primary cutoff meeting both historical limits and the 95% coverage target advances to a new-audio comparison. If none do, retain the original 500 ms compact reference in the main study. Keep any extra comparisons separate from E02.
