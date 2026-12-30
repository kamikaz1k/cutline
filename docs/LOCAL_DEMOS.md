# Local demos

For a comparison that works from a clean checkout, open the [offline timing study](../output/cutline-huggingface/space/index.html) in a browser. You can also use the [Hugging Face Space](https://huggingface.co/spaces/kamikaz1k/cutline) if you have access.

The players below use locally prepared speech and contain explicit language. The launchers print the address for the current machine. Connect the Mac and iPhone to Tailscale and open the printed address on the phone. Use the path shown below after the port. The published source contains no listening recordings or device addresses.

## Dashboard

Start [monitor_podcast.command](../scripts/monitor_podcast.command) on port 8767. Try `/#tradeoffs` for coverage versus interruptions, `/#choices` for phone results or `/#training-run` for the depth comparison. Other sections include `/#playback`, `/#archive`, `/#ideas`, `/#iphone`, `/#models` and `/#spelling`.

## Listening room

Start [listen.command](../scripts/listen.command) on port 8768. The [listening guide](../listening/README.md) explains the controls. The delay, first sound, fast and blend comparisons use `/?test=delay`, `/?test=first`, `/?test=fast` and `/?test=blend&clip=12`.

## Earlybird

Start [earlybird_compare.command](../scripts/earlybird_compare.command) on port 8769. The [local experiment](EARLYBIRD_LOCAL.md) describes the settings.

## Recovery

Start [earlybird_recovery.command](../scripts/earlybird_recovery.command) on port 8770 for the [second classifier comparison](EARLYBIRD_RECOVERY.md).

## Tuned Nemotron

Follow the [Nemotron replay instructions](NEMOTRON_FINETUNE_REPLAY.md#listen) for the private comparison on port 8771.

## Cadence

Start [cadence20.command](../scripts/cadence20.command) on port 8772. Use `/#article` for the study and `/#listen` for playback.

## Blind listening

Start [phone-listening.command](../scripts/phone-listening.command) on port 8773. Try `/#500` to compare edits with half a second of preview.

## Depth comparison

Start [depth_listen.command](../scripts/depth_listen.command) on port 8774. Try `/#500` or jump to `/#500/primary/4` and `/#500/primary/5`. The [depth results](DEPTH_RESULTS.md) explain the comparison.
