"""Make offline listening pairs from all first-phoneme disagreements.

Use only the original, continuous replay. Never run a model or change the
measured alert times. Selected snippets are for inspection, not estimation.
"""

import csv
import hashlib
import json
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAIRED = ROOT / "artifacts/podcasts/paired"
OUT = ROOT / "artifacts/podcasts/earlybird"
AUDIO = OUT / "listen"
RATE = 16000
ORDER = ("earlybird", "nemotron")


def part(raw, case, clip, cuts):
    """Return a 3 s listening slot. The reference onset is 1.2 s into it."""
    onset = int(case["start"])
    end = int(case["end"])
    lo = max(onset - 1000, clip["a"])
    hi = min(onset + 1600, clip["b"])
    assert lo <= onset < end <= hi
    x = raw[lo * 16 : hi * 16].copy()
    # Reproduce the iPhone lab's 1 kHz tone on the absolute sample clock.
    for start, stop in cuts:
        i = np.arange(16 * max(lo, start), 16 * min(hi, stop))
        if i.size:
            ramp = np.minimum(1, np.minimum(i - start * 16, stop * 16 - 1 - i) / 80)
            x[i - lo * 16] = (4587 * ramp * np.sin((i % 16) * np.pi / 8)).astype("<i2")
    # A short fade at the two excerpt edges, never inside the labeled word.
    count = min(80, (onset - lo) * 16, (hi - end) * 16)
    if count:
        ramp = np.arange(count) / count
        x[:count] = (x[:count] * ramp).astype("<i2")
        x[-count:] = (x[-count:] * ramp[::-1]).astype("<i2")
    slot = np.zeros(3 * RATE, dtype="<i2")
    offset = (1200 + lo - onset) * 16
    slot[offset : offset + len(x)] = x
    return slot


def stamp(seconds):
    return f"{seconds // 60}:{seconds % 60:02d}"


def main():
    report = json.loads((OUT / "test-earlybird.report.json").read_bytes())
    reference = json.loads((PAIRED / "test-reference.json").read_bytes())
    with wave.open(str(PAIRED / "test.wav"), "rb") as f:
        assert (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, RATE, 2)
        data = f.readframes(f.getnframes())
    assert hashlib.sha256(data).hexdigest() == report["pcmSha256"] == reference["pcmSha256"]
    x = np.frombuffer(data, dtype="<i2")
    with (ROOT / "artifacts/matchbox/public/naturalvoices/audio_license.csv").open() as f:
        license_tags = {a.strip(): b.strip() for a, b in list(csv.reader(f))[1:]}
    with (OUT / "test-earlybird.pairs.csv").open() as f:
        rows = list(csv.DictReader(f))
    clips = {c["clip"]: c for c in reference["clips"]}
    AUDIO.mkdir(exist_ok=True)
    guide = []
    for delay, results in report["budgets"].items():
        pairs = [
            r
            for r in rows
            if r["bufferMS"] == delay and r["earlybird_accepted"] != r["nemotron_accepted"]
        ]
        expected = results["paired"]["accepted"]
        assert len(pairs) == expected["onlyNemotron"] + expected["onlyEarlybird"]
        assert sum(r["earlybird_accepted"] == "True" for r in pairs) == expected["onlyEarlybird"]
        path = AUDIO / f"{delay}ms.wav"
        with wave.open(str(path), "wb") as f:
            f.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            for i, r in enumerate(pairs):
                assert license_tags[r["recording"]] == "cc-by"
                clip = clips[r["clip"]]
                assert int(r["start"]) == clip["events"][0]["a"]
                for model in ORDER:
                    player = results["methods"][model]["player"]
                    f.writeframes(part(x, r, clip, player["cuts"]).tobytes())
                guide.append(
                    {
                        "delay_ms": delay,
                        "pair": i + 1,
                        "earlybird_start": stamp(6 * i),
                        "nemotron_start": stamp(6 * i + 3),
                        "source_id": r["clip"],
                        "word": r["word"],
                        "first_sound_ms": int(r["first"]) - int(r["start"]) if r["first"] else "",
                        "two_alignments_agree": r["agrees"],
                        "earlybird": r["earlybird_result"],
                        "nemotron": r["nemotron_result"],
                    }
                )
        with wave.open(str(path), "rb") as f:
            assert f.getnframes() == len(pairs) * 6 * RATE
        print(path.name, len(pairs), "pairs", stamp(len(pairs) * 6))
    with (AUDIO / "index.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(guide[0]))
        w.writeheader()
        w.writerows(guide)
    notice = (ROOT / "podcasts/App/Resources/Notice.txt").read_text()
    credits = notice[notice.index("https://huggingface.co/datasets/JHU-SmileLab/") :]
    (AUDIO / "Source.txt").write_text(
        "Private research listening. Explicit speech may remain. Each six-second pair starts "
        "with Earlybird and repeats with Nemotron three seconds later. Target onset is 1.2 s "
        "into each side. We cropped the excerpts, applied short edge fades, added gaps and "
        "bleeped the exact intervals from the continuous test. See index.csv for the source "
        "of every example.\n\nThese are NaturalVoices VC 870 h podcast excerpts by Du and "
        "colleagues. The source metadata marks each selected recording CC BY.\n\n" + credits
    )


if __name__ == "__main__":
    main()
