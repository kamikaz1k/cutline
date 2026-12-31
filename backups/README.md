# Recovering Cutline experiments

Start with a checkout of the [research code](https://github.com/kamikaz1k/cutline). Use Python 3.11 or 3.12 and run the commands from the project root. The [Space](https://huggingface.co/spaces/kamikaz1k/cutline) and [offline page](../output/cutline-huggingface/space/index.html) show the timing comparison without needing any of the large files.

**For the app**, use the [public player setup](../podcasts/README.md#prepare-a-mac). The TinyASR pack and Silero VAD come from [Telegram](https://huggingface.co/TelegramMessenger/TinyASR). The two Nemotron exports come from [Cutline Pods](https://huggingface.co/kamikaz1k/cutline-pods). The private archives below are only for research recovery.

## What is stored where

| Group | Contents | Files | Size, decimal GB | Source |
| --- | --- | ---: | ---: | --- |
| `model` | Trained checkpoints, phone exports, configurations and research records | 474 | 18.51 | [Model inventory](model.json) · Private Hub model `kamikaz1k/cutline` |
| `predictions` | 584 historical score arrays and 614 provenance and checksum files | 1,198 | 21.53 | [Prediction inventory](dataset.json) · Private Hub dataset `kamikaz1k/cutline-predictions` |
| `packed` | Two training views and the training layers for the probe | 1,001 | 11.13 | Retained Zstandard packs on the original Mac |
| `probe` | Development and test layers for the probe | 2 | 2.59 | Retained feature shards and normalization on the original Mac |
| `front` | Earlybird training features before the speech layers | 121 | 10.28 | Original recordings, alignment, weights and prefix records on the Mac |
| `stock` | Frozen Nemotron development representations | 36 | 4.54 | Frozen encoder and the retained development prefixes on the Mac |

Both inventories are public. They list the project-relative path, size and SHA-256 of each archived file. Only accounts with access can open the private repositories on Hugging Face. The [verification record](remotes.json) identifies the reviewed commits. The [cleanup inventory](cleanup-20261230.json) covers a different set. It lists the 584 score arrays plus 1,160 local cache files. The prediction sidecars and active scores remain local. The model files are outside the cleanup set.

On 30 December 2026, fresh downloads of all 1,682 project files matched the originals by size and SHA-256. That count includes two archive cards, two manifests and the six files in the Space. The history review covered 18 model commits, 26 prediction commits and two Space commits. Anonymous access failed for all three private repositories. A separate restore test recovered a Nemotron score array and an Earlybird weight file, then verified that a second restore left both files untouched.

Later on 30 December, the [GitHub checkout](https://github.com/kamikaz1k/cutline) and the [Space](https://huggingface.co/spaces/kamikaz1k/cutline) became public. Both archives stayed private. The [verification record](remotes.json) preserves both private archive revisions and now pins the public Build 12 Space. All six files matched the checkout in a fresh signed-out download. See the [release notes](../docs/HUGGING_FACE.md) for the model card and Space revisions.

The 50.07 GB cleanup set has two recovery paths. The 21.53 GB of historical scores require access to the private prediction archive. The other 28.54 GB can be rebuilt offline on the original Mac. The recovery test reconstructed all 1,160 local files in temporary directories and matched every original SHA-256. That included 9,196 development clips for Nemotron and 30,768 training clips for Earlybird. Neither reconstruction trains a model.

Recordings, transcripts, timing annotations, speaker lists, intermediate speech features and personal settings stay outside these repositories. The archives omit 11 machine-specific training, billing and selection records. Keep the underlying downloads, local run records and `data-cache` for exact research replay. A Git checkout and the Hub archives do not reproduce the private speech corpus.

## Restore from Hugging Face

For the iPhone app, follow [Cutline Pods setup](../podcasts/README.md#prepare-a-mac) and run `podcasts/Scripts/prepare-pods.sh`. It prepares TinyASR, both Nemotron detectors and the Spotify SDK without signing in. To restore only the two Metal detectors from the [public model release](https://huggingface.co/kamikaz1k/cutline-pods), run `podcasts/Scripts/prepare-models.sh --restore`.

For research recovery, use an environment with `huggingface_hub` and sign in with `hf auth login` using an account that has access to the repository listed [above](#what-is-stored-where). No token belongs in the checkout. The following commands show how to restore individual folders or a specific comparison.

```sh
python3 scripts/restore_cutline.py model
python3 scripts/restore_cutline.py model --prefix artifacts/podcasts/paired --restore
python3 scripts/restore_cutline.py predictions --prefix artifacts/detection/depth/w4/dev/d06-e08 --restore
python3 scripts/restore_cutline.py predictions --prefix artifacts/detection/depth/w4/dev/d06-e08 --check
```

The default action lists the number of missing files and bytes. Use `--restore` without a prefix to recover a whole group. `--check` hashes local content and exits with a nonzero status if anything is absent. `--verify-source` downloads or reconstructs a fresh copy, verifies every selected byte and discards the temporary copy. Expect the full transfer size for that operation.

| To replay | Prefix for the `predictions` group | Arrays |
| --- | --- | ---: |
| Earlybird secondary configurations | `artifacts/detection/student` | 14 |
| 4-bit depth selection on development clips | `artifacts/detection/depth/w4/dev` | 360 |
| 4-bit secondary tests | `artifacts/detection/depth/w4/test` | 210 |

The restore tool verifies checksums before placing files. It stops on any conflicting file and rejects symbolic links. Files already in place remain unchanged. A failed transfer can be resumed by repeating the same command. Use a filesystem that supports hard links. The temporary directories are created inside the checkout.

## Recover local caches

For the packed features, install NumPy and the `zstd` executable. For the remaining groups, use the same research environments as the [phone replay](../docs/PHONE_REPLAY.md) and [Nemotron replay](../docs/NEMOTRON_FINETUNE_REPLAY.md).

```sh
export PYTHONPATH=.:.phonemeenv:src
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.trainenv/bin/python -B scripts/restore_cutline.py packed --restore
.trainenv/bin/python -B scripts/restore_cutline.py probe --restore
.trainenv/bin/python -B scripts/restore_cutline.py front --verify-inputs
.trainenv/bin/python -B scripts/restore_cutline.py stock --verify-inputs
```

The last two commands verify the inputs without starting inference. Actual reconstruction of `front` and `stock` uses the original MLX environment, performs inference and can consume GPU time. Run one group at a time. The original algorithms write their entire group to scratch before installation. Allow at least 11 GB of scratch space for the larger group.

```sh
"$CUTLINE_MLX_PYTHON" -B scripts/restore_cutline.py front --restore
"$CUTLINE_MLX_PYTHON" -B scripts/restore_cutline.py stock --restore
```

Set `CUTLINE_MLX_PYTHON` to the interpreter used for the original MLX runs. The restore tool fixes the batch budget at 3,072 frames for Earlybird and 1,344 for frozen Nemotron. The 2,048-frame setting used in other Nemotron runs produced slightly different float16 values in partial batches. Changes to the numerical stack or encoder may also affect the output. The tool checks each file against the original SHA-256 before installing it. Use a new run directory for a new result.

## Before sharing

Run `uv run scripts/check_doc_links.py --staged` from the repository root to check relative links, images and Markdown headings in the proposed Git tree. Omit `--staged` to check the latest commit. A file on the research Mac counts only if it is present in that tree, with the same capitalization. Open external links separately while signed out.

Run `node tests/space_comparison.cjs` from the checkout. This offline test exercises all 72 combinations of delay, cut precision, threshold and comparison model in the Space against its aggregate CSV. It needs no private research inputs.

Use `python3 scripts/check_release_privacy.py --staged` before a commit, then `python3 scripts/check_release_privacy.py` against all locally available Git history. Run a credential scanner such as `gitleaks git --log-opts=--all --redact` too. Inspect generated files, binary metadata, archives, links and all remote branches manually. Keep signing and device settings in the ignored locations in the [phone guide](../podcasts/README.md).

Before changing visibility, run `python3 scripts/check_release_privacy.py --hub` in a signed-in environment with `huggingface_hub`. It compares the public static Space and both private archives, file counts and sizes, branches, tags, conversions and pull requests against the reviewed snapshot. It checks the local manifests and all six Space files. This reads Hub metadata only. Inspect any changes and repeat the full download and history review for a new revision. Visibility changes happen separately.

These checks address identifying information and credentials. Review data permissions and model redistribution separately before publishing. The [release notes](../docs/HUGGING_FACE.md) discuss the model provenance and the limits of the benchmark. The source, static Space, public iPhone release, model archive and prediction archive have independent visibility settings.
