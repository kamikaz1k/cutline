# Release a Cutline Pods model

The [public model repository](https://huggingface.co/kamikaz1k/cutline-pods) is a small, independent distribution for the iPhone app. Keep the [research archives](../../backups/README.md) private. Never copy a research repository's history into the public repository.

**Build 12** uses [Telegram TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) and Silero VAD by default for podcasts. They are fetched from the upstream repository by [the setup script](../Scripts/prepare-pods.sh). This release procedure covers only the two Cutline Nemotron exports. Updating this card does not require republishing the weights or changing the pinned download revision.

## Review the candidate

1. Record the upstream model revision, modification history, training data sources, license and redistribution terms. Confirm the required notices travel with both the release and the app. Review the [release notes](../../docs/HUGGING_FACE.md).
2. Check the proposed detector against the current release on the same speech, word boundaries and false-cut controls. Include the 100, 250 and 500 ms first-phoneme results, whole-word coverage, false cuts, device speed and the size of the installed model. Distinguish simulated deadlines from prerecorded playback. Explain any regressions and update the model card.
3. Export just the inference binaries and JSON maps. Record the reviewed byte counts and SHA-256 values in [manifest.json](manifest.json), matching the verified [research inventory](../../backups/model.json). Review the JSON fields, vocabulary, decision rules and tensor layout. Keep recordings, clip identifiers, labels, transcripts, private paths, evaluation outputs, signing files and credentials out of the release.

## Stage and publish

From the project root, use a fresh staging directory outside the checkout.

```sh
release=$(mktemp -d)
podcasts/Scripts/prepare-models.sh --stage "$release/publish"
ls -la "$release/publish"
```

The command stages files locally. It has no upload step. If a file is missing, differs from the reviewed inventory, or references the wrong binary, fix the export before continuing.

| Allowed release files | Purpose |
| --- | --- |
| `NemoStream.bin`, `NemoStream.json` | 4-bit Nemotron and rules |
| `NemoRapid.bin`, `NemoRapid.json` | Tuned encoder and rules |
| `README.md`, `manifest.json` | Model card and verification data |
| `NVIDIA-License.txt`, `Notice.txt` | License, attribution and changes |

Review all eight files, including a credential scan. The Hub also supplies its own `.gitattributes`. Publish only the contents of the reviewed directory to the **model** repository `kamikaz1k/cutline-pods`. Every commit there is public. Record the full 40-character Hugging Face commit in [revision.txt](revision.txt) on GitHub. Keep the previous commit accessible to older checkouts.

## Verify before updating the app source

1. In a clean copy with no Hub login or private resources, run `podcasts/Scripts/prepare-models.sh --restore` and then `podcasts/Scripts/prepare-models.sh --check`. Verify the binary hashes against the manifest. Repeat the restore offline to check file reuse.
2. Follow [the build steps](../README.md#prepare-a-mac). Verify both exports and notices are in the phone app. Check that the simulator omits the Metal weights. Check settings migration, background handoff and the optional local sample separately.
3. Check the public links while signed out. Verify the private model and prediction archives still require authentication. Run the [source privacy checks](../../backups/README.md#before-sharing) and review the staged Git changes before pushing.

To roll back, restore the prior manifest, Hub revision, matching checked-in tensor map and compatible player code together. Leave the research archives untouched.
