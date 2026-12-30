# Timing offset check

Planned after the epoch-eight development sweep and before any new classifier scores on the test set. This supplements the [original plan](CADENCE20_PROTOCOL.md). It cannot replace or change the primary results.

Every training, development and test word onset falls on a multiple of 80 ms relative to its own recording. That matters because the deeper context path updates every 80 ms. The 116-word uninterrupted check puts many of the same words at a different alignment but changes their surrounding speech too.

Use the locked primary model for each delay. Add 20, 40 or 60 ms of leading silence to each of the 10,610 clips, including the negative groups. Shift all labels equally. Preserve the unshifted tick count by using a little less trailing padding. No speech is cut. Keep the original service trace aligned to the model clock and the controls' original exposure hours. Count every alert, including those in the padding. Recompute the waveform features and all affected speech states. Do not change thresholds, service assumptions, feature normalization or cooldown.

For each phase compare the 20 ms detector with the identical checkpoint and rule allowed to act only every fourth tick. Also show the development-calibrated 80 ms control where available. Report both edit grids. Keep each offset separate, count words that pass in every alignment, and distinguish them from words that pass at only some offsets. Check the negative counts at every offset, including paired differences from the fixed-rule control. These are repeated views of the same 938 words. Do not pool them into a larger sample or pick the winning phase. Historical winners were measured on the original clips. Use those scores only on the original alignment.

A second, cheaper check uses the original stored scores throughout. It samples the same decision rule at four offsets while keeping speech features and score smoothing fixed. This isolates the effect of skipping opportunities to act. It cannot show whether moving the waveform changes what the model hears.

