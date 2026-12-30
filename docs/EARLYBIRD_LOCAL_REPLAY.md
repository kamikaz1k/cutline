# Reproducing the local Earlybird pilot

Start in `realtime-audio-censor-poc` on Apple silicon. Read the [selection rules](EARLYBIRD_LOCAL_PROTOCOL.md) and [stock experiment](EARLYBIRD_PROTOCOL.md). The reference corpus, audio, training predictions, test times, pinned Earlybird checkpoint and speech aligner are already cached on this Mac. No downloader is part of this experiment. The audio stays local. Use a fresh copy of the experiment directories for a new comparison. Preserve the original split manifests, locked detector, data, profiles and replay shards together. Original training IDs are resumable only with the same configuration.

### Environments

The extraction and training environments use Python 3.11.16, PyTorch 2.8.0, NumPy 2.2.6, safetensors 0.8.0 and PocketSphinx 5.1.1. Python 3.12.9, MLX 0.32.0 and NumPy 2.5.1 run the Apple GPU path. Live MLX detection has no dependency on the teacher, PyTorch head builder, transcript generator or forced aligner.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TOKENIZERS_PARALLELISM=false TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export PYTHONPATH=.phonemeenv
T=.trainenv/bin/python
M=../lfm-audio-inference-lab/.venv/bin/python
```

### Verify or rebuild the feature cache

For the original training views after cleanup, run `"$T" -B scripts/restore_cutline.py packed --restore` first. The [retained feature packs](../backups/README.md) contain the exact arrays for both views and the training layer probe. This step uses the local CPU and Zstandard.

```sh
nice -n 12 "$T" -Bu -m detection.bird_data
nice -n 12 .earlybirdenv/bin/python -Bu -m detection.bird_reference
nice -n 12 "$M" -Bu -m detection.bird_encoder
nice -n 12 "$M" -Bu -m detection.bird_cache train dev
nice -n 12 "$M" -Bu -m detection.bird_cache train --view shift
```

At an 80 ms step the first update has 20 ms of audio and 60 ms of left padding. Each update consumes only the next 1,280 samples. Attention with right context is recomputed near the boundary using the audio available at that instant. No provisional features near that boundary can become committed history until finalized. The six 320-dimensional features are normalized per tap, scaled by 20 and rounded to int8. The original weights are unpacked through the upstream loader. Inference uses half precision for the encoder matrices.

Train-only shifted features change the first observation to 40, 60 or 80 ms. Label windows and cooldowns use the actual clock. The development and test clocks remain unchanged. Clip order and length are deterministic across the two cached views.

### Compare detector heads

```sh
nice -n 12 "$T" -Bu -m detection.bird_fit --run 1 --kind joint
nice -n 12 "$T" -Bu -m detection.bird_fit --run 2 --kind later
nice -n 12 "$T" -Bu -m detection.bird_fit --run 3 --kind distill
nice -n 12 "$T" -Bu -m detection.bird_fit --run 4 --kind joint --shift
nice -n 12 "$T" -Bu -m detection.bird_choose 1 2 3 4
nice -n 12 "$T" -Bu -m detection.bird_diagnose 1 2 3 4
nice -n 12 "$T" -Bu -m detection.bird_blend 1 2 3 4
nice -n 12 "$T" -Bu -m detection.bird_history 4
```

Each run trains a fresh 674,928-parameter classifier with the same seed, two causal convolution blocks, dropout, AdamW and a one-cycle learning rate. Twelve epochs each have 500 batches. A batch contains multiple independent, right-padded sequences. Padding contributes no loss. The three later outputs correspond to onset ages 240–465, 480–705 and 720–965 ms. Joint training adds 80–225 and 160–305 ms outputs, word activity and two timing objectives based on the first sound. Seven objective windows and one activity window are supervised separately. The gate combines the evidence into one stream of class-specific alerts with a 720 ms same-class cooldown.

The later-only comparison trains three later windows. Its unused early and activity outputs receive no supervision. The distillation run adds soft labels from the existing Nemotron classifier in the three matching windows. It reads training predictions only. Every epoch saves a training state, including the optimizer, plus the development counts for each trial threshold. The best model is kept separately. `bird_choose` calibrates a broader range on the winning epoch.

### Test the optimizer and compare schedules

Set `BASE` to the chosen jointly supervised run. The smoke test performs 20 training batches on the first two training shards without saving any model changes. It checks the split point, gradient norms and actual updates to the last two speech layers. The adaptation step computes features directly from waveforms. Its four fixed layers do not receive gradients. The optimizer starts from the head’s selected checkpoint with new randomized input phases, dropout, gradient accumulation and a lower learning rate for the upper speech layers. The original head stays available.

```sh
BASE=4
nice -n 12 "$M" -Bu -m detection.bird_package 4
nice -n 12 "$M" -Bu -m detection.bird_adapt --base 1 --smoke
nice -n 12 "$M" -Bu -m detection.bird_adapt --base "$BASE" --run 5 --epochs 2
nice -n 12 "$T" -Bu -m detection.bird_choose 5
nice -n 12 "$T" -Bu -m detection.bird_diagnose 5
```

Run the next commands only on completed checkpoints. The 20 and 40 ms schedules subdivide input time. Their temporal classifier still uses samples 80 and 160 ms apart in its first convolution. The encoder drops provisional states separately at every cutoff, including the new ones. Each schedule has its own threshold for the same budget. The shorter schedules are separate tests on development.

### Freeze the model and its settings

Run 5 won the prespecified primary score in this study. A new experiment must make its choice without test feedback. Use these commands for a fresh reproduction. The packaged model is sufficient for normal use.

```sh
nice -n 12 "$M" -Bu -m detection.bird_package 5
nice -n 12 "$T" -Bu -m detection.bird_presets 5
nice -n 12 "$M" -Bu -m detection.bird_replay verify --config models/detection/earlybird-pilot/candidate-05.json
nice -n 12 "$M" -Bu -m detection.bird_speed --config models/detection/earlybird-pilot/candidate-05.json
"$T" -B -c 'from detection.bird_choose import seal; seal(5)'
nice -n 12 "$M" -Bu -m detection.bird_cadence 5 40
nice -n 12 "$M" -Bu -m detection.bird_cadence 5 20
"$T" -B -c 'from detection.bird_cadence import seal_cadence; seal_cadence(40); seal_cadence(20)'
"$T" -B -m detection.bird_bundle
```

The 80 ms checkpoint contains the primary weights, gate, auxiliary profiles and endpoint rules. Each other clock references that locked file's digest. The speed check alternates two implementations on three training inputs. Reuse a constant attention mask only after the last cached position is real, with identical outputs and an improvement in both mean and median time on the 80 ms schedule.

### Compare on test speech

```sh
nice -n 12 "$M" -Bu -m detection.bird_replay verify
nice -n 12 "$M" -Bu -m detection.bird_replay continuous
for step in 40 20
do
  nice -n 12 "$M" -Bu -m detection.bird_replay continuous --config "models/detection/earlybird-pilot/clock-$step.json" --folder "artifacts/detection/earlybird-pilot/serial-$step"
done
nice -n 12 "$M" -Bu -m detection.bird_replay paced
nice -n 12 "$M" -Bu -m detection.bird_replay isolated
"$T" -Bu -m detection.bird_score --clips 3240 --preview
"$T" -Bu -m detection.bird_score --publish
"$T" -Bu -m detection.bird_phase
"$T" -Bu -m detection.bird_recovery 3240 10610
"$T" -Bu -m detection.bird_opportunity 3240 10610
"$T" -Bu -m detection.bird_groups
"$T" -Bu -m detection.bird_candidates
nice -n 12 "$T" -Bu -m detection.bird_transfer align
nice -n 12 "$M" -Bu -m detection.bird_transfer predict
nice -n 12 "$T" -Bu -m detection.bird_transfer score --publish
"$T" -Bu -m detection.bird_tables
nice -n 12 "$M" -Bu -m detection.bird_listen
"$T" -Bu -m detection.bird_player
"$T" -Bu -m scripts.nv_dashboard --snapshot artifacts/detection/earlybird-pilot/results.html
```

The 19-minute real-clock run must take its full duration. The isolated run writes a checkpoint every 30 clips and resumes on the same command. It charges measured per-update processing and any backlog, resetting history only between clips. The original Nemotron trace comes from the same manifest, including ordering, and its recorded queue is independently checked again. The two tests and the 3,240-clip prefix overlap.

The phase diagnostic reuses the 20 ms scores to compare four staggered 80 ms decision clocks, using the original profiles without fitting. The recovery and opportunity checks use only saved timings and alerts. They measure overlap between edits, available speech at each deadline and actual coverage of the words identified by the [original estimate](EARLYBIRD_PILOT.md). All three diagnostics run on CPU.

The transfer diagnostic reuses the existing DC interviews, Common Voice read speech, calls and clean LibriSpeech recordings. Check source order against each Nemotron replay. Align just the marked words and save the hashes of the resampled PCM used for alignment. In the MLX environment predict margins for batches of causal prefixes. For longer recordings, preserve 80 earlier updates (6.4 seconds) at each join, well beyond the combined receptive field. Verify the last 16 overlapping predictions agree. Apply the decision rule once across the reconstructed recording and score both systems using a fixed 8 ms per update. This avoids mistaking batch throughput for real-time processing.

`bird_listen` replays the 50.97-second podcast mix. `bird_player` checks all nine edited WAVs and builds the [offline listening page](../artifacts/detection/earlybird-pilot/listen/index.html). The page embeds the original audio and exact mute spans. It contains explicit speech. Loop one clip and change methods or delay to hear the same passage. Adaptive uses the delay-specific f20 profile and conditional extension. Timing comes from replay on the Mac. Once loaded the page does no recognition and needs no network.

For phone playback over Tailscale use [the private mix](LOCAL_DEMOS.md#earlybird). If the Mac restarts, open [earlybird_compare.command](../scripts/earlybird_compare.command) to regenerate and serve that single page. This uses the listening room’s same-owner iOS address check. It has no upload or analysis endpoint. The original listening app on port 8768 runs separately. The final command in the reproduction block saves a [read-only dashboard snapshot](../artifacts/detection/earlybird-pilot/results.html). It includes aggregate counts only.

### Try an input locally

```sh
APP=artifacts/detection/earlybird-pilot/cutline-earlybird.zip
"$M" -I "$APP" --profile delay250_f20 --extend --output preview.wav podcasts/App/Resources/PodcastMix.wav
```

Choose a fresh output name. Use `--step-ms 40` or `--step-ms 20` to change the input schedule. The default is 80. Select `delay100_f20` or `delay500_f20` to change the delay, or omit the profile to use the same gate for every delay. The archive emits JSON alerts and can process a raw PCM stream using a hyphen for the input.

### Verify the portable training graph locally

The original run 5 optimizer uses MLX. For a future Modal comparison, [bird_torch.py](../detection/bird_torch.py) expresses its 80 ms speech model and temporal classifier in PyTorch. It reads the same weights and exports the same array format. It uses FP32 math and can differ near a threshold from the Mac's FP16 speech kernels. It has no MLX dependency. For the four independent classifier fits, `bird_fit` can also select CUDA explicitly. The local runs used MPS and MLX.

```sh
nice -n 12 "$T" -Bu -m detection.bird_port_check --compare-local
nice -n 12 "$T" -Bu -m detection.bird_port_check --all-dev --progress
"$T" -B -m detection.bird_preflight
"$T" -IB artifacts/detection/earlybird-pilot/cutline-torch-check.zip --device cpu --batches 2
```

The first command compares three original training clips to saved encoder taps and 48 development clips to the saved run 5 margins. The second checks every development clip, regenerating each alert sequence with the same gate. It writes [aggregate CPU results](../artifacts/detection/earlybird-pilot/torch-check-cpu-dev.json). The optional progress flag shares counts on the dashboard. The model and thresholds stay unchanged. There is no reason to move the evaluation corpus to a training provider.

The [PyTorch check archive](../artifacts/detection/earlybird-pilot/cutline-torch-check.zip) contains the tuned weights, code and notices. It needs only Python, NumPy and PyTorch. It checks prefix invariance, gradients and exact export using generated noise. The optional benchmark runs one warm-up step and up to 100 timed optimizer steps on a disposable copy. No data loader, real labels, audio or customer credentials are involved. A later GPU check can run that same archive with `--device cuda --batches 100` in a compatible environment. Actual job setup, CUDA validation, data transfer, training throughput and cost are still open. These commands do not contact Modal.

### Checks

```sh
PYTHONPATH=.phonemeenv:src "$T" -B -m pytest -q -p no:cacheprovider detection/tests matchbox/tests listening/test_room.py listening/test_audio.py tests
node --test matchbox/tests/dashboard.test.js listening/engine.test.js
```

The next recovery study can verify the saved training-only partition with `"$T" -B -m detection.bird_folds`. The `indices` function maps the saved order onto an equivalent feature-cache order by clip ID and audio hash. Read the [recovery plan](RESEARCH_IDEAS.md#prepare-a-recovery-classifier) before fitting. Creating the partition does not train a model.

The [local status page](LOCAL_DEMOS.md#dashboard) shows aggregate counters. Running experiments publish into this page. Per-clip signals remain in the local experiment folder.
