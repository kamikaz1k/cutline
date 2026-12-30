# Separate precision check for E13

29 December 2026 · [Main test](DEPTH_PROTOCOL.md) · [Timing](DEPTH_TIMING.md)

The later 16-layer checkpoint lost 60 development catches at 100 ms after export. The 20 ms reference also uses larger weights than the main 4-bit students. Check how much depends on compression before attributing a gap to the number of retained layers. This comparison was added after inspecting 16-layer development results and before testing any student. It is a secondary check.

- Use all eight existing snapshots with the unchanged half-precision encoder weights, the same front end and the standard classifier. Do not train again. These are the saved inference weights before 4-bit compression. Training used higher precision for optimizer updates.
- Use the exact 540 development options, ranking, cut budgets, scoring clocks and test split from the primary study. Select the FP16 settings independently on development speech and seal their file hashes before testing FP16. Report each precision's chosen settings. Do not select between the two based on test results.
- In a separate paired diagnostic, compare 4-bit and FP16 outputs from the same checkpoint using the same settings selected on 4-bit development speech. Report decision changes as well as shifts in both kinds of false alert. Reapplying a cutoff calibrated for different weights is a stress test. Recalibrated results answer the operating-point question.
- Compare the actual files with the existing reference at each delay. A detector bigger than that reference does not save storage even if it has fewer layers. The extra 6-layer, half-classifier export belongs to the 4-bit comparison only.
- Preserve downloaded models, training receipts, calibration choices, scored edits and hashes. Full per-tick diagnostic arrays can use temporary scratch storage. Keep the original 4-bit predictions for reuse.
