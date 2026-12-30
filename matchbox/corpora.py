"""Prepare separate real-speech sets. No YouTube audio or voice cloning."""

import argparse
import csv
import hashlib
import io
import json
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from scipy.signal import resample_poly

from .vocabulary import LABEL, RATE, words

BASE = Path("artifacts/matchbox")
PUBLIC = BASE / "public"


def write_row(folder, name, row, audio):
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / (name + ".wav")
    sf.write(file, audio, RATE)
    row.update(audio=file.name, seconds=len(audio) / RATE, split=folder.name)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(row) + "\n")
    tmp.replace(file.with_suffix(".json"))


class Aligner:
    """Wav2Vec2 emission spikes give approximate acoustic regions, not gold boundaries."""

    def __init__(self, device):
        self.device = device
        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        self.model = (
            bundle.get_model(dl_kwargs={"model_dir": "models/training", "weights_only": True})
            .eval()
            .to(device)
        )
        self.vocab = bundle.get_labels()

    @torch.inference_mode()
    def infer(self, batch):
        # This bundle uses temporal group normalization. Even masked zero
        # padding can erase short words in mixed-duration batches.
        results = []
        for audio in batch:
            tensor = torch.from_numpy(audio).unsqueeze(0).to(self.device)
            logits, _ = self.model(tensor)
            results.append(logits[0].log_softmax(-1).cpu())
        return results

    def align(self, logp, text):
        tokens = words(text.replace("’", "'"))
        transcript = "|".join(tokens).upper()
        ids = [self.vocab.index(c) for c in transcript]
        if not ids or len(ids) + sum(a == b for a, b in zip(ids, ids[1:])) > len(logp):
            return None
        aligned, scores = torchaudio.functional.forced_align(logp[None], torch.tensor([ids]))
        spans = torchaudio.functional.merge_tokens(aligned[0], scores[0].exp())
        if [s.token for s in spans] != ids:
            return None
        events = []
        i = 0
        for word in tokens:
            if word in LABEL:
                pieces = spans[i : i + len(word)]
                # Character posterior spikes are sparse. Allow a small acoustic
                # margin around the first/last spike within adjacent separators.
                a = max(spans[i - 1].start if i else 0, pieces[0].start - 3)
                b = min(
                    spans[i + len(word)].end if i + len(word) < len(spans) else len(logp),
                    pieces[-1].end + 3,
                )
                events.append(
                    dict(
                        word=word,
                        start=a * 0.02,
                        end=b * 0.02,
                        alignment_score=float(np.mean([s.score for s in pieces])),
                    )
                )
            i += len(word) + 1
        return events


def common_voice(device):
    """Hold all CV clips out. Speaker IDs unavailable, repeated texts common."""
    path = BASE / "cv" / "test"
    aligner = Aligner(device)
    with (PUBLIC / "cv_corpus_cleaned_annot.csv").open() as f:
        rows = list(csv.DictReader(f))
    tasks = []
    failures = []
    start = time.monotonic()

    def flush():
        for (name, row, audio), scores in zip(tasks, aligner.infer([t[-1] for t in tasks])):
            events = aligner.align(scores, row["text"])
            if not events:
                failures.append(name)
                continue
            row.update(events=events, alignment="wav2vec2-ctc")
            write_row(path, name, row, audio)
        tasks.clear()

    with zipfile.ZipFile(PUBLIC / "cleaned_cv.zip") as z:
        for ix, item in enumerate(rows):
            name = Path(item["path"]).stem
            if (path / (name + ".json")).exists() and not any(
                w in LABEL for w in words(item["sentence"])
            ):
                continue
            text = item["sentence"]
            data, sr = sf.read(io.BytesIO(z.read("cleaned_cv/" + item["path"])), dtype="float32")
            audio = resample_poly(data, RATE, sr)
            row = dict(source="Lameus/cleaned_cv", speaker="unknown", text=text, kind="read", events=[])
            if any(w in LABEL for w in words(text)):
                tasks.append((name, row, audio))
                if len(tasks) == 8:
                    flush()
            else:
                write_row(path, name, row, audio)
            if ix % 200 == 0:
                print(ix, "elapsed", round(time.monotonic() - start, 2), flush=True)
        if tasks:
            flush()
    print("CV excluded", failures, "elapsed", time.monotonic() - start)


def libri(subset):
    """Reserve all of test-clean. Dev-clean is partitioned by narrator."""
    path = PUBLIC / (subset + ".tar.gz")
    md5 = {
        "dev-clean": "42e2234ba48799c1f50f24a7926300a1",
        "test-clean": "32fa31d27d2e1cad72775fee3f4849a9",
    }
    with path.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != md5[subset]:
            raise ValueError("Incomplete LibriSpeech download")
    root = BASE / "libri"
    texts = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if member.name.endswith(".trans.txt"):
                for line in archive.extractfile(member).read().decode().splitlines():
                    key, text = line.split(maxsplit=1)
                    texts[key] = text
    speakers = sorted(set(k.split("-")[0] for k in texts))
    counts = {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.name.endswith(".flac"):
                continue
            key = Path(member.name).stem
            speaker = key.split("-")[0]
            text = texts[key]
            if any(w in LABEL for w in words(text)):
                counts["excluded"] = counts.get("excluded", 0) + 1
                continue
            split = "test" if subset == "test-clean" else "dev" if speaker in speakers[::5] else "train"
            folder = root / split
            folder.mkdir(parents=True, exist_ok=True)
            file = folder / (key + ".flac")
            counts[split] = counts.get(split, 0) + 1
            if file.with_suffix(".json").exists():
                continue
            file.write_bytes(archive.extractfile(member).read())
            info = sf.info(file)
            if info.samplerate != RATE or info.channels != 1:
                raise ValueError("Unexpected sample format")
            row = dict(
                source="LibriSpeech/" + subset,
                speaker="libri-" + speaker,
                split=split,
                text=text,
                kind="clean",
                events=[],
                audio=file.name,
                seconds=info.duration,
            )
            file.with_suffix(".json").write_text(json.dumps(row) + "\n")
    print(subset, counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("subset", choices=("dev-clean", "test-clean", "cv"))
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(3)
    if args.subset == "cv":
        common_voice(args.device)
    else:
        libri(args.subset)
