# Cutline public release and private archives

**Building the app?** [Cutline Pods](https://huggingface.co/kamikaz1k/cutline-pods) offers both Nemotron iPhone exports, matching tensor maps, checksums and license notices. Follow [iPhone setup](../podcasts/README.md#prepare-a-mac) for an anonymous download. Only the four inference files are needed from this release. See [how to promote a new model](../podcasts/Release/Promote.md).

The first [public model revision](https://huggingface.co/kamikaz1k/cutline-pods/tree/f8d8bef2cf55a4af6e130346902765b0ed34773a) was verified without authentication. Both binary and JSON pairs matched the research inventory. A clean unsigned iPhone Release build included both pairs and the model license. A clean simulator build omitted the Metal files. The podcast sample, MatchboxNet packages and per-recording results remain separate.

On 30 December 2026 the [GitHub source](https://github.com/kamikaz1k/cutline) at `64beeeb` and the [static comparison Space](https://huggingface.co/spaces/kamikaz1k/cutline) at `ecd375d` became public. Both opened without authentication. The six public files matched the reviewed SHA-256 values and the Space passed all 72 combinations. Its initial commit contains the default static template. GitHub's two commits passed the privacy and credential scans. A public checkout includes experiment descriptions, aggregate results, configuration and the backup inventories. It excludes the research recordings and binary detectors.

The [model archive and historical predictions](../backups/README.md) remain private. Anonymous requests for both returned HTTP 401. The model archive contains third-party weights and modified checkpoints with unresolved redistribution notices. The score archive contains time-varying class evidence for individual recordings. It does not contain raw audio. Check whether the score traces could be linked back to recordings and review source terms before considering a separate release.

**The Space covers the original timing study.** There is a useful finding even if we never ship this detector. A faster decision clock helps at 100 ms. At 250 ms a five-word lead on separate clips comes with substantially more muting around target words, and it costs an extra ordinary alert on continuous playback. At 500 ms the previous staged system wins.

For a public title, use **Can we catch a word in time?** Lead with the /f/ example and show the 100 ms result as 156 of 938. A headline about a 53% relative gain would obscure the 782 targets still failing the rule.

## Follow-up after distillation

The [26.3 MB Earlybird study](EARLYBIRD_DISTILL.md) makes a useful second article. At 500 ms, the small detector learned enough from Original’s scores to catch 48 more words in time than the same architecture trained on labels alone. It still caught 648 of 938 against the 704 target. Even perfect timing of all its existing matches would yield only 664. That separates the remaining recognition problem from the editing problem.

Keep the [app comparison](PHONE_VALIDATION.md) separate from the original benchmark. Its clocks differ. The new speech is a small cross-check with automatic labels, and the two compact detectors have no measured iPhone throughput. Report each test’s denominator alongside the tradeoff. A single speaker pair accounts for the compact finalist’s apparent edge over Tuned in the long conversations.

The public Space contains aggregate results and a reproducible scoring example from the earlier study. Research checkpoints, the listening page and speech features remain private. Later phone and distillation reports use different timing assumptions.

## Published comparison and companion draft

- [Local reading copy](CUTLINE_STORY.md) and [public article draft](../output/cutline-huggingface/article.md)
- [Interactive preview without audio](../output/cutline-huggingface/space/index.html) and [Space overview](../output/cutline-huggingface/space/README.md)
- [Method](../output/cutline-huggingface/space/METHODS.md), [scorer](../output/cutline-huggingface/space/metric.py), [primary and sensitivity rows](../output/cutline-huggingface/space/aggregate.csv) and [timing checks](../output/cutline-huggingface/space/checks.csv)
- A local review bundle at `output/cutline-huggingface.zip` contains those seven files.

The article remains a draft. Both the public Space and the [private phone edition](LOCAL_DEMOS.md#cadence) include the full text under **Story**. Only the contents of `space/` belong at a Space repository root. The [static HTML SDK](https://huggingface.co/docs/hub/main/spaces-sdks-static) can serve `index.html` with the supplied [README configuration](https://huggingface.co/docs/hub/main/spaces-config-reference). It needs no inference backend. A [Hub article](https://huggingface.co/docs/hub/blog-articles) is a good companion if the account is eligible. The same prose can live in a repository README if article publishing is unavailable.

The build has no upload step. It checks seven explicitly selected UTF-8 files, the archive after reopening, allowed links, article placeholders, CSV fields, references and the zero-offset cross-check. The separate listening page embeds real speech. Keep that page, the private dashboard, the project folder and the local experiment cache off the Hub. Nobody should need to sign in, grant microphone access or send a recording to explore the published figures.

## Scope and limitations of the phone release

**Generalization.** These 938 timed targets were reused in many studies. Three linked groups supply 573. The first phoneme boundaries come from automatic alignment. All labeled onsets in all three partitions occur at multiples of 80 ms. Of the 156 original successes at 100 ms, 50 failed on at least one shifted recording. With 60 ms of leading silence the 100 ms detector made 27 ordinary false alerts, one above its original ceiling and five above Earlybird on the same input. The [paired check](CADENCE20.md#rerun-the-100-ms-leader-at-the-same-offsets) belongs beside the headline result. We need new speakers and shows to estimate false-alert rates in actual use.

**Provenance.** The starting point was the [MLX conversion](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b) at [revision e550040](https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b/tree/e550040c0478027ed679b2b6b0d055502c103663). The local model card and the conversion page name the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). The [upstream NVIDIA model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) currently names [OpenMDW 1.1](https://openmdw.ai/license/1-1/). The [NVIDIA revision at conversion time](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/tree/3d84923842d4425b4c10a8eca776858b8af9765c) used the NVIDIA Open Model License. The [later card change](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b/commit/24b151a851dd15909e1fc611b11bb2da52b9fc81) left the source checkpoint checksum unchanged. This release carries the [license from the conversion](../podcasts/App/Resources/NVIDIA-License.txt) and a [notice describing the changes](../podcasts/Release/Notice.txt).

**Other models.** The [MatchboxNet source](https://catalog.ngc.nvidia.com/orgs/nvidia/nemo/models/commandrecognition_en_matchboxnet3x1x64_v2/-) has separate [catalog terms](https://developer.nvidia.com/legal/terms). Redistribution of the compact models has not been established. Public builds work without them.

**Recordings.** The [NaturalVoices release](https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h) was filtered against its [per-recording table](https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv). The local check in `artifacts/detection/cadence20/results/provenance.json` confirms that the retained 1,152 training, 244 development and 261 test recordings were all tagged `cc-by`. An entry in a source table is not a complete attribution chain. Check the relevant source, labeling model and derived-data terms before making any wider release. Exclude recordings, transcripts, speaker information, per-clip timing, feature tensors and embeddings from this draft. The numerical inputs can carry recoverable speech.

**Usability.** The [player](../podcasts/README.md) supplies preprocessing, Metal inference and the bounded editor. Each JSON map carries its decision rules. Neither binary is a stand-alone transcription pipeline. The [detector guide](../podcasts/Tuned.md) distinguishes the timing study from simulated podcast playback and reports false cuts.

## What to ask readers

The most useful feedback is whether the first sound is acceptable for different openings and languages, how to evaluate intelligibility without giving the answer away, and which clean edits are especially disruptive. Avoid requesting private podcast recordings or unredacted speech. Aggregate scores from the included metric are enough to start a discussion.
