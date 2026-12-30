# Do the same changes appear across recordings?

The 938 annotated words fall into **34 linked groups**. The largest three contribute 250, 193, 130 words respectively. Only 365 targets remain when all three are omitted. A group links appearances of the same known speakers and recordings. This is not a count of individual speakers.

This post hoc check uses the same locked predictions as the [main comparison](EARLYBIRD_RECOVERY_TABLES.md). No decision, weight or threshold changes. Small positive and negative counts should be read alongside the paired intervals and the two false-alert counts in that report.

## Sensitivity to sources

Positive counts favor the main verifier over the reference. **Net** means fewer completely audible words. **Covered** is the change in correct-class first-sound coverage. Each range is the remaining overall change after leaving out any one linked group. Wins and losses count groups in which the measure improved or worsened, with ties omitted. The last column excludes the three largest groups together and reports net / covered. Counts are unscaled.

| ms | Reference | Net | Omit one | Wins / losses | Covered | Omit one | Wins / losses | Omit top three |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | Adaptive Earlybird | 117 | +86 to +117 | 18 / 0 | 16 | +7 to +22 | 13 / 4 | +53 / +17 |
| 100 | Staged Nemotron | 4 | -11 to +31 | 13 / 7 | 103 | +79 to +103 | 23 / 0 | +3 / +46 |
| 100 | Second direct head | -18 | -20 to -12 | 4 / 7 | 24 | +13 to +26 | 13 / 3 | -9 / +12 |
| 100 | Class penalty allowed | 127 | +91 to +127 | 18 / 0 | 17 | +8 to +23 | 13 / 4 | +54 / +17 |
| 250 | Adaptive Earlybird | 0 | -3 to +5 | 9 / 6 | 35 | +24 to +37 | 13 / 4 | -2 / +8 |
| 250 | Staged Nemotron | -118 | -120 to -70 | 4 / 13 | 199 | +147 to +201 | 24 / 1 | -43 / +77 |
| 250 | Second direct head | 5 | +2 to +6 | 7 / 4 | 11 | +6 to +12 | 8 / 3 | +1 / +3 |
| 250 | Class penalty allowed | 25 | +17 to +26 | 12 / 1 | 58 | +43 to +58 | 16 / 0 | +12 / +23 |
| 500 | Adaptive Earlybird | -1 | -10 to +5 | 7 / 10 | 3 | -5 to +8 | 7 / 10 | -11 / -8 |
| 500 | Staged Nemotron | -168 | -169 to -106 | 3 / 17 | -78 | -80 to -40 | 7 / 13 | -63 / -33 |
| 500 | Second direct head | -3 | -6 to +1 | 4 / 5 | -2 | -5 to +2 | 5 / 5 | -4 / -4 |
| 500 | Class penalty allowed | 13 | +7 to +14 | 7 / 1 | 21 | +13 to +22 | 8 / 1 | +4 / +7 |

## Layer changes on the same words

Changes are relative to the input on the left. Positive target changes favor the right side. Intervals are pointwise 95% percentiles in percentage points from 5,000 paired group resamples. Positive false changes mean **more** ordinary / similar alerts. These models share a cost assumption and a development budget, while actual test alert counts differ. This study compares specific trained heads. It cannot identify a causal effect of a layer independent of training randomness or compression.

| ms | Change | Net | Interval (pp) | Covered | Interval (pp) | False change |
| --- | --- | --- | --- | --- | --- | --- |
| 100 | Nemotron 24 → Nemotron 16 | 420 | +39.78 to +49.47 | 52 | +3.59 to +7.19 | +7 / +10 |
| 100 | Nemotron 16 → 16 + 24 | -28 | -5.04 to +0.68 | -6 | -1.61 to +0.57 | -10 / +0 |
| 100 | 16 + 24 → 16 + 24 + Earlybird scores | 22 | -1.51 to +6.75 | 28 | +1.43 to +5.59 | +4 / -5 |
| 100 | 16 + 24 → 16 + 24 + spectrum | -34 | -6.21 to -1.85 | -9 | -2.73 to +0.99 | +2 / -7 |
| 100 | 16 + 24 + Earlybird scores → 16 + 24 + scores + spectrum | -54 | -7.25 to -3.69 | -27 | -5.68 to -1.06 | -11 / -1 |
| 250 | Nemotron 24 → Nemotron 16 | 380 | +36.05 to +43.56 | 475 | +44.32 to +56.52 | +6 / +5 |
| 250 | Nemotron 16 → 16 + 24 | -7 | -2.31 to +1.22 | -1 | -1.48 to +1.43 | -5 / +4 |
| 250 | 16 + 24 → 16 + 24 + Earlybird scores | -4 | -2.98 to +2.98 | 2 | -2.79 to +3.50 | +2 / -6 |
| 250 | 16 + 24 → 16 + 24 + spectrum | -2 | -2.93 to +2.31 | -40 | -6.57 to -2.11 | +5 / -5 |
| 250 | 16 + 24 + Earlybird scores → 16 + 24 + scores + spectrum | -47 | -6.95 to -2.84 | -44 | -6.45 to -2.60 | -9 / +0 |
| 500 | Nemotron 24 → Nemotron 16 | 187 | +15.07 to +23.82 | 256 | +22.42 to +31.66 | +0 / +7 |
| 500 | Nemotron 16 → 16 + 24 | 40 | +2.52 to +6.68 | 17 | +0.00 to +4.15 | -3 / -3 |
| 500 | 16 + 24 → 16 + 24 + Earlybird scores | -9 | -2.82 to +2.02 | -8 | -3.52 to +2.61 | +1 / -2 |
| 500 | 16 + 24 → 16 + 24 + spectrum | -22 | -5.25 to -0.67 | -23 | -5.45 to -0.21 | +4 / +0 |
| 500 | 16 + 24 + Earlybird scores → 16 + 24 + scores + spectrum | -24 | -4.93 to -1.18 | -35 | -6.80 to -1.41 | -6 / +1 |

The holdout was already used in earlier rounds. The estimates are exploratory and no multiple-testing adjustment has been applied. Confirmation requires new shows, with thresholds fixed before collection.
