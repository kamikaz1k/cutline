# What to share on Hugging Face

The [private recovery guide](../backups/README.md) describes what is archived for the experiments. The advice below concerns a future public release. The static Space, score archive and model archive each have their own visibility setting. Publishing the Space does not require publishing the other two.

**Publish the experiment first. Keep the weights and speech private for now.** There is a useful finding even if we never ship this detector. A faster decision clock helps at 100 ms. At 250 ms a five-word lead on separate clips comes with substantially more muting around target words, and it costs an extra ordinary alert on continuous playback. At 500 ms the previous staged system wins.

For a public title, use **Can we catch a word in time?** Lead with the /f/ example and show the 100 ms result as 156 of 938. A headline about a 53% relative gain would obscure the 782 targets still failing the rule.

## Follow-up after distillation

The [26.3 MB Earlybird study](EARLYBIRD_DISTILL.md) makes a useful second article. At 500 ms, the small detector learned enough from Original’s scores to catch 48 more words in time than the same architecture trained on labels alone. It still caught 648 of 938 against the 704 target. Even perfect timing of all its existing matches would yield only 664. That separates the remaining recognition problem from the editing problem.

Keep the [app comparison](PHONE_VALIDATION.md) separate from the original benchmark. Its clocks differ. The new speech is a small cross-check with automatic labels, and the two compact detectors have no measured iPhone throughput. Report each test’s denominator alongside the tradeoff. A single speaker pair accounts for the compact finalist’s apparent edge over Tuned in the long conversations.

I would share aggregate results and a reproducible scoring example after review. Keep research checkpoints and compressed profiles private. The listening page and speech features remain on the research Mac. The current draft below covers the earlier study only. Nothing in this update publishes it.

## Prepared for review

- [Local reading copy](CUTLINE_STORY.md) and [public article draft](../output/cutline-huggingface/article.md)
- [Interactive preview without audio](../output/cutline-huggingface/space/index.html) and [Space overview](../output/cutline-huggingface/space/README.md)
- [Method](../output/cutline-huggingface/space/METHODS.md), [scorer](../output/cutline-huggingface/space/metric.py), [primary and sensitivity rows](../output/cutline-huggingface/space/aggregate.csv) and [timing checks](../output/cutline-huggingface/space/checks.csv)
- A local review bundle at `output/cutline-huggingface.zip` contains those seven files.

The article and Space are separate drafts. Both the public preview and the [private phone edition](LOCAL_DEMOS.md#cadence) include the full text under **Story**. Only the contents of `space/` belong at a Space repository root. The [static HTML SDK](https://huggingface.co/docs/hub/main/spaces-sdks-static) can serve `index.html` with the supplied [README configuration](https://huggingface.co/docs/hub/main/spaces-config-reference). It needs no inference backend. A [Hub article](https://huggingface.co/docs/hub/blog-articles) is a good companion if the account is eligible. The same prose can live in a repository README if article publishing is unavailable.

The build has no upload step. It checks seven explicitly selected UTF-8 files, the archive after reopening, allowed links, article placeholders, CSV fields, references and the zero-offset cross-check. The separate listening page embeds real speech. Keep that page, the private dashboard, the project folder and the local experiment cache off the Hub. Nobody should need to sign in, grant microphone access or send a recording to explore the published figures.

## Why hold the checkpoint?

**Generalization.** These 938 timed targets were reused in many studies. Three linked groups supply 573. The first phoneme boundaries come from automatic alignment. All labeled onsets in all three partitions occur at multiples of 80 ms. Of the 156 original successes at 100 ms, 50 failed on at least one shifted recording. With 60 ms of leading silence the 100 ms detector made 27 ordinary false alerts, one above its original ceiling and five above Earlybird on the same input. The [paired check](CADENCE20.md#rerun-the-100-ms-leader-at-the-same-offsets) belongs beside the headline result. We need new speakers and shows to estimate false-alert rates in actual use.

**Provenance.** The starting point was the [MLX conversion](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b) at [revision e550040](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b/tree/e550040c0478027ed679b2b6b0d055502c103663). The local model card and the conversion page name the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). The [upstream NVIDIA model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) currently names [OpenMDW 1.1](https://openmdw.ai/license/1-1/). Trace the exact base revision and applicable terms, preserve attribution and modification notices and resolve the difference before distributing any weights. The labels alone do not settle which terms apply to this copy. We have not determined whether distribution is permitted for this revision.

**Recordings.** The [NaturalVoices release](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h) was filtered against its [per-recording table](https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv). The local check in `artifacts/detection/cadence20/results/provenance.json` confirms that the retained 1,152 training, 244 development and 261 test recordings were all tagged `cc-by`. An entry in a source table is not a complete attribution chain. Check the relevant source, labeling model and derived-data terms before making any wider release. Exclude recordings, transcripts, speaker information, per-clip timing, feature tensors and embeddings from this draft. The numerical inputs can carry recoverable speech.

**Usability.** This is a custom detector with a specific feature path, decision cadence, classifier and bounded editor. Publishing only the encoder would not reproduce a single edit. If the next evaluation supports release, provide a minimal streaming runner, pinned preprocessing, threshold configuration, a synthetic timing fixture, hashes and an example with cleared rights. Include a [model card](https://huggingface.co/docs/hub/model-cards) describing the two control groups, label uncertainty, limited vocabulary, failure modes, hardware and latency distributions. Verify a fresh installation against the saved outputs and publish under a deliberate license after review.

## What to ask readers

The most useful feedback is whether the first sound is acceptable for different openings and languages, how to evaluate intelligibility without giving the answer away, and which clean edits are especially disruptive. Avoid requesting private podcast recordings or unredacted speech. Aggregate scores from the included metric are enough to start a discussion.
