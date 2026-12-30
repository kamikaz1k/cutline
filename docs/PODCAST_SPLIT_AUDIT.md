# Additional recording links from the downloaded audio

This note supplements the [fixed podcast protocol](PODCAST_PROTOCOL.md). It records a split correction made after the last archive passed its checksum and before any full-corpus calibration or podcast test inference. It leaves the original sampling plan, scoring definitions, candidate thresholds and false-alarm limits intact.

## What changed

The source recording IDs are not unique programs. Of the 51,405 recovered selections from 1,663 source IDs, 51,319 have distinct PCM. Eighty-six exact waveforms occur twice. The pairs link nine sets of recording IDs. Five pairs of source IDs have identical lists of transcript segments, including their start and end strings. Using at least three distinct matches with identical start, end and lowercased text longer than 35 characters finds the same nine sets. This is evidence of repeated material, without identifying any speaker.

Of the repeated waveforms, 21 occur in both training and development. None of the test waveforms are repeated in another split. The three pairs of IDs spanning splits link two development components to training. The same recording may contain further shared speech even if those exact clips were not sampled on both sides.

## Rule used for the main runs

1. Join all original groups connected by exact PCM matches before filtering. This turns 883 original groups into 879 connected groups. Use the resulting IDs for the split check and group resampling.
2. Exclude all 42 entries with cross-split PCM from the retained manifests, including two positive clips on each side. Within one split keep at most one acceptable copy of each exact waveform.
3. Withhold the rest of the two affected development components. The additional 174 clips are all controls, 150 in the random sample and 24 in the near-miss sample. This removes no further positive examples. Stop if the data changes in a way that would exclude another positive or link a test component to a different split.
4. Keep every downloaded recording in the cache, including excluded copies. Training may use only entries in the final training manifest. Character supervision must match that manifest. The two earlier partial runs are excluded from the final selection and evaluation.

Run `.trainenv/bin/python -m scripts.nv_overlap` to regenerate [aggregate evidence](../artifacts/matchbox/naturalvoices/overlap.json). Exact audio and transcript matching can miss recompressed versions, edits or other appearances by the same speaker. The connected components are a precaution against identified overlap. They cannot certify all speakers are independent.
