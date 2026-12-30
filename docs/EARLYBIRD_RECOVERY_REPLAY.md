# Repeat the recovery experiment

The existing checkpoints and test caches suffice for local replay. No Modal account or network connection is necessary to try a WAV. The [protocol](EARLYBIRD_RECOVERY_PROTOCOL.md), [feature study](EARLYBIRD_FEATURES.md) and [training timings](EARLYBIRD_MODAL.md) explain what is compared.

From the project root on this Mac, use the environments prepared for the [local pilot](EARLYBIRD_LOCAL_REPLAY.md). MLX uses Python 3.12. Use the training environment on Python 3.11 for scoring. The single-stream CPU verifier compiles [step.c](../detection/recovery/step.c) once with the system C compiler and Accelerate.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
T=.trainenv/bin/python
M=../lfm-audio-inference-lab/.venv/bin/python
R=artifacts/detection/earlybird-recovery
```

## Try an audio file

The [streaming runner](../detection/recovery/stream.py) shares the 80 ms speech updates between the two heads and emits JSON alerts on stdout. The input must be 16 kHz, mono, signed 16-bit PCM WAV. Use `-` instead of the input path for raw little-endian PCM on stdin. The first update uses 20 ms of real audio and left padding. The optional output uses the bounded edit buffer, a fixed playback delay, adaptive endpoints and measured computation times. It refuses to overwrite an existing file.

```sh
"$M" -m detection.recovery.stream podcasts/App/Resources/PodcastMix.wav \
    --delay-ms 250 --output /tmp/cutline-verifier-demo.wav
"$M" -m detection.recovery.stream --check
```

Use `--delay-ms 100`, `250` or `500`. The default tier is `matched`. The optional `--tier guarded`, `adaptive_limit` and `preserve` settings correspond to the other development choices. The live check verifies temporal agreement on the 51-second mix, then stores fresh service times. It does not replace the separate archived timing data used by the main tables.

The [release manifest](../models/detection/earlybird-recovery/detector.json) pins the original Earlybird run 5 and five small verifier files. The [additional manifest](../models/detection/earlybird-recovery/alternatives.json) provides `--tier direct` and `--tier wait` with the adaptive development limits. Only a single additional file is loaded per configuration. The two stages use about 24.29 MB of stored weights together. The original app and original detector remain available.

## Repeat the evaluation with retained data

```sh
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.evaluate
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.probe_eval evaluate
"$T" -B -m detection.recovery.report
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.audit
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.budget
```

The first two commands replay all preselected configurations with their existing prediction and cost arrays. The third writes the comparison tables. The fourth checks sensitivity to the largest groups of related recordings. Add `--publish` to the report step to refresh the aggregate counters on the research dashboard. The dashboard exposes counts, never the raw decisions or the feature files. The per-word, per-clip and confidence interval records live in `$R/results`. Timing and acquisition records live in `$R`. The layer experiment is under `$R/probe`. Recorded timing can be reused exactly. Fresh measurements may change which edge of a 20 ms edit boundary a decision falls on.

## Recreate missing feature or decision caches

To recover the original arrays after cleanup, use the [local restore tool](../backups/README.md). The first command unpacks both training views and the probe's training array. The second rebuilds the two evaluation arrays from retained feature shards. Both check the original hashes before installing a file.

```sh
PYTHONPATH=.:.phonemeenv:src "$T" -B scripts/restore_cutline.py packed --restore
PYTHONPATH=.:.phonemeenv:src "$T" -B scripts/restore_cutline.py probe --restore
```

These commands describe the data dependencies and the order used in the experiment. Run in a separate experiment directory when changing code, checkpoints or inputs. The locks are checked before scoring. The training inputs and reference sets are described in [the local pilot](EARLYBIRD_LOCAL_REPLAY.md). Feature files contain private speech information. The local-only reference metadata includes manually curated exclusions and recording or speaker links.

```sh
# Adaptive baseline and training-only feature packs
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.pack
"$M" -B -m detection.recovery.observations dev
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.probe_inputs train

# The returned verifier checkpoints must be present for these stages.
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.predict dev
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.calibrate --seal
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.live
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.probe_inputs dev
"$M" -B -m detection.recovery.probe_eval dev
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.probe_eval calibrate
"$T" -B -m detection.recovery.stream --export

# Frozen test replay. The baseline cache is independent of both classifiers.
"$M" -B -m detection.recovery.observations test --rest 0.055
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.predict test
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.probe_inputs test
"$M" -B -m detection.recovery.probe_eval test
```

Repeat the evaluation step above after regenerating predictions. To recreate the continuous check and listening room, the saved podcast streams and reference ledgers from the pilot must be present.

```sh
"$M" -B -m detection.recovery.continuous test --capture
"$M" -B -m detection.recovery.continuous mix --capture
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.layers_live check
"$M" -B -m detection.recovery.layers_live mix --rest 0.06
"$M" -B -m detection.recovery.layers_live test --rest 0.037
"$T" -B -m detection.recovery.alternatives
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.stream_audit
"$T" -B -m detection.recovery.report
"$T" -B -m detection.bird_player --recovery
"$T" -B -m listening.serve --recovery --local
```

This last command serves only the rendered player at `http://127.0.0.1:8770/`. Omitting `--local` uses the existing restricted Tailscale setup. The page contains explicit speech and the edited versions. It never runs the models on the phone. The [shortcut](../scripts/earlybird_recovery.command) reuses the saved comparisons. The `budget` command replays the layer heads with the historical service traces. The `layers_live` commands instead feed one closed PCM block at a time to the full-precision streaming encoder and the frozen two-layer head, preserving history. The optional pause occurs outside the service timer. All three gates share the same features.

The `stream_audit` command uses the completed `budget` results, verifies the clip identities and absolute word and first-sound boundaries, then compares those exact 116 targets with and without detector resets. It also checks how the recorded computation times change the same alerts when a queue is present. [The output](../artifacts/detection/earlybird-recovery/continuous/test-audit.json) contains aggregate counts. Run `report` again after the continuous checks to include the supplementary rows in the tables.

### Training-only confusion review

```sh
"$T" -B -m detection.recovery.hard_negatives
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.cue_timing
PYTHONPATH=.phonemeenv "$T" -B -m detection.recovery.cue_timing --pad-ms 160
```

These optional diagnostics use the original training-only excluded-fold predictions and retained annotation archive. Their outputs are private listening-review candidates, with no label changes or model updates. Zero and 160 ms of padding refer to offline forced alignment. The padding never enters streaming inference.

## Cloud training recipe

Training was completed and all copies were verified. The previous temporary profile and volume are gone. The following describes a fresh, billable run, not a dependency of local playback. Start in an isolated copy with the two retained feature packs, the original check archive, an authenticated Modal client (1.7.1 in this run), and the matching selection inputs. Reuse the archived source files if reproducing the original recipes. The [launcher](../scripts/recovery_modal.py) checks the exact training indexes, the preflight archive and the project root before submitting a worker. The [first training archive](../artifacts/detection/earlybird-recovery/work-ebd8ef878c6d/worker.zip) and [probe archive](../artifacts/detection/earlybird-recovery/probe/probe-84dffa1eed9e/worker.zip) are retained locally.

```sh
C="$R/client/bin/python"
"$C" scripts/recovery_modal.py check
"$C" scripts/recovery_modal.py upload
"$C" scripts/recovery_modal.py train
"$C" scripts/recovery_modal.py layers
"$C" scripts/recovery_modal.py probe
```

The launcher runs one worker at a time with external network access disabled for the job. It requests one available GPU from a short list. The main and probe runs both used A10s. Each training command fetches and hashes its outputs. If retrieval was interrupted use `get` or `get-probe` respectively. After both complete, the optional `cleanup` subcommand verifies every local training shard and worker output, verifies the identity and exact contents of that run's private staging volume, then removes just that volume. Keep the local feature packs and downloaded copies. Use a private profile and never put credentials in a run directory.

## Tests

```sh
PYTHONPATH=.phonemeenv "$T" -B -m pytest -q -p no:cacheprovider \
    detection/tests/test_recovery.py detection/tests/test_bird_pilot.py listening/test_room.py
node --test matchbox/tests/dashboard.test.js
```
