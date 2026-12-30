"""Sensitivity check on additional CC BY-NC-SA CORAAL research speech, local only.

See docs/PHONE_VALIDATION.md for acknowledgments and the predeclared rule.
No material from this module is used in training or export.
"""

import argparse
import hashlib
import re
import subprocess
import wave
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

from matchbox.vocabulary import LABEL
from scripts.interviews import MIRROR, STORE, VERSION, WEB
from .fresh_score import FRESH, GRADES, MODES, grade, stats, trace
from .shared import BUDGETS, digest, read, write

CHECKS = FRESH / "checks"
AUDIO = CHECKS / "sources"
SIG = {
    "DCA": "47cb933f448f3569487b4315d96e19e8aa626006a130790dc7d47645035c7e82",
    "PRV": "bafbfbcbe9cc8d5c253c61fa8aa6b5f20d59cc49148cdf2749e2f49c05d38863",
    "ROC": "2ecd90411c1590c7fa687c3047857124ed588e603e145f93af79ac8a9f73b37b",
}
MANIFEST = "11b3212aba6aa1b6d0aaf499400aed7f1c2d4343be6c36b73ed45611a1a8dbf8"
MATCH = re.compile(r'xmin = ([0-9.]+)\s+xmax = ([0-9.]+)\s+text = "([^"]*)"')
PHONE = {"shit": "sh", "damn": "d", "fuck": "f", "fucking": "f"}
EXPECTED = Counter(ROC=30, DCA=8, PRV=3)


def fetch(url, path, sha, size=None):
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".part")
        subprocess.run(
            [
                "curl",
                "-fsSL",
                "--proto",
                "=https",
                "--proto-redir",
                "=https",
                "--retry",
                "3",
                "--connect-timeout",
                "25",
                "--max-time",
                "1000",
                "--continue-at",
                "-",
                "-o",
                str(temp),
                url,
            ],
            check=True,
        )
        assert digest(temp) == sha
        temp.replace(path)
    assert digest(path) == sha
    if size is not None:
        assert path.stat().st_size == size


def aligned(grid):
    """All exact target words from every speaker. Timestamps are integer milliseconds."""
    tiers = {}
    for part in grid.split('name = "')[1:]:
        key = part.split('"', 1)[0]
        assert key not in tiers
        tiers[key] = [
            (round(float(a) * 1000), round(float(b) * 1000), w.lower().strip())
            for a, b, w in MATCH.findall(part)
        ]
    found = []
    for speaker, items in tiers.items():
        if not speaker.endswith(" - words"):
            continue
        target = [(a, b, w) for a, b, w in items if w in LABEL]
        if not target:
            continue
        phones = {a: (b, v) for a, b, v in tiers[speaker[:-5] + "phones"]}
        for a, b, w in target:
            p, symbol = phones[a]
            assert symbol == PHONE[w] and a < p < b
            found.append(dict(word=w, label=LABEL[w], times=[a, b], first=p))
    return sorted(found, key=lambda e: e["times"])


def plan():
    CHECKS.mkdir(exist_ok=True, parents=True)
    assert digest(STORE / "files.json") == MANIFEST
    files = {Path(r["path"]).stem: r for r in read(STORE / "files.json")}
    rows = []
    for part, sha in SIG.items():
        p = CHECKS / f"{part}_MFA_2019.06.zip"
        fetch(f"{WEB}/aligned/{p.name}", p, sha)
        with zipfile.ZipFile(p) as archive:
            for file in sorted(archive.namelist()):
                if not file.endswith(".TextGrid") or Path(file).name.startswith("."):
                    continue
                found = aligned(archive.read(file).decode())
                if not found:
                    continue
                key = Path(file).stem
                assert re.fullmatch(part + r"_[A-Za-z0-9_]+", key)
                item = files[key]
                assert item["path"] == "wav/" + key + ".wav"
                rows.append(
                    dict(
                        key=key,
                        source=part,
                        events=found,
                        size=item["size"],
                        sha=item["lfs"]["oid"],
                    )
                )
    assert sum(r["size"] for r in rows) == 2737402184 and len(rows) == 12
    assert Counter(r["source"] for r in rows for _ in r["events"]) == EXPECTED
    lock = CHECKS / "plan.json"
    data = dict(
        sources=SIG,
        version=VERSION,
        files=MANIFEST,
        beforeMS=8000,
        afterMS=2000,
        rows=rows,
    )
    if lock.exists():
        assert read(lock) == data
    else:
        write(lock, data)
    print(
        "CORAAL local validation",
        len(rows),
        "recordings",
        sum(EXPECTED.values()),
        digest(lock),
    )
    return data


def transfers(data):
    AUDIO.mkdir(exist_ok=True)
    for i, row in enumerate(data["rows"]):
        path = AUDIO / (row["key"] + ".wav")
        fetch(
            f"{MIRROR}/resolve/{VERSION}/wav/{path.name}", path, row["sha"], row["size"]
        )
        print(i + 1, "/", len(data["rows"]), "verified", row["size"])


def windows(events, length, before, after):
    ranges = []
    for e in events:
        a, b = e["times"]
        left = max(0, (a - before) // 80 * 80)
        right = min(length, b + after)
        if not 0 <= left <= a < e["first"] < b <= right:
            raise ValueError("Annotation outside source")
        if ranges and left <= ranges[-1][1]:
            ranges[-1][1] = max(ranges[-1][1], right)
            ranges[-1][2].append(e)
        else:
            ranges.append([left, right, [e]])
    return ranges


def prep(data):
    import soundfile as sf
    from pocketsphinx import Decoder
    from scipy.signal import resample_poly

    from ..phone_alignment import SETTINGS, isolate
    from ..earlybird_corpus import pcm

    decoder = Decoder(**SETTINGS)
    labels = []
    for i, r in enumerate(data["rows"]):
        path = AUDIO / (r["key"] + ".wav")
        assert digest(path) == r["sha"]
        with sf.SoundFile(path) as f:
            rate = f.samplerate
            length = (len(f) * 1000) // rate
            ranges = windows(r["events"], length, data["beforeMS"], data["afterMS"])
            for j, (a, b, events) in enumerate(ranges):
                # Resample from a whole-second origin, with at least a 1 s guard where possible.
                start = max(0, a // 1000 - 1)
                f.seek(start * rate)
                x = f.read(
                    (b // 1000 + 2 - start) * rate, dtype="float32", always_2d=True
                ).mean(1)
                assert np.all(np.isfinite(x))
                buf = resample_poly(x, 16000, rate)
                sl = buf[16 * (a - start * 1000) : 16 * (b - start * 1000)]
                assert len(sl) == (b - a) * 16
                signal = np.rint(32768 * sl).clip(-32768, 32767).astype("<i2")
                ident = f"mfa_{i:02d}_{j:03d}"
                dest = CHECKS / (ident + ".wav")
                if not dest.exists():
                    with wave.open(str(dest), "wb") as out:
                        out.setparams(
                            (1, 2, 16000, len(signal), "NONE", "not compressed")
                        )
                        out.writeframes(signal.tobytes())
                rec = dict(
                    id=ident,
                    group=r["source"],
                    recording=i,
                    path=str(dest),
                    samples=len(signal),
                    sha256=hashlib.sha256(signal).hexdigest(),
                )
                pcm(rec)
                words = []
                for e in events:
                    rel = [t - a for t in e["times"]]
                    p, why = isolate(decoder, signal, e["word"], *rel)
                    first = e["first"] - a
                    words.append(
                        dict(
                            e,
                            times=rel,
                            first=first,
                            agrees=p is not None and abs(p - first) <= 40,
                            forced=dict(times=rel, first=p),
                            quality=why,
                        )
                    )
                labels.append(
                    dict(rec, events=words, raw_count=len(words), agrees=True)
                )
    assert len({r["sha256"] for r in labels}) == len(labels)
    playlist = [
        dict({k: r[k] for k in ("id", "path", "samples", "sha256")}, shift=0)
        for r in labels
    ]
    for p, doc in ((CHECKS / "labels.json", labels), (FRESH / "mfa.json", playlist)):
        if p.exists():
            assert read(p) == doc
        else:
            write(p, doc)
    total = sum(r["samples"] for r in labels) / 16000
    print(
        len(labels),
        "windows",
        round(total, 2),
        "s",
        sum(e["agrees"] for r in labels for e in r["events"]),
        "boundaries within 40 ms",
    )


def score(methods):
    data = read(CHECKS / "labels.json")
    assert sum(r["raw_count"] for r in data) == sum(EXPECTED.values())
    for method in methods:
        results = {}
        for ms in (500,) if method == "direct" else BUDGETS:
            traces = [trace(r, method, 0) for r in data]
            modes = {}
            for mode in MODES:
                clips = [
                    grade(r, t, method, ms, mode)
                    for r, t in zip(data, traces, strict=True)
                ]
                alternate = [
                    grade(r, t, method, ms, mode, True)
                    for r, t in zip(data, traces, strict=True)
                ]
                detail = GRADES / f"{method}-mfa-{ms}-{mode}.json"
                s = stats(clips)
                by_region = {
                    region: stats([c for c in clips if c["group"] == region])
                    for region in SIG
                }
                assert s["n"] == 41 and all(
                    by_region[g]["n"] == EXPECTED[g] for g in SIG
                )
                alt = stats(alternate)
                write(
                    detail, dict(stats=s, clips=clips, realigned=alt, regions=by_region)
                )
                modes[mode] = dict(
                    stats=s,
                    file=detail.name,
                    sha=digest(detail),
                    realigned=alt,
                    regions=by_region,
                )
            results[str(ms)] = modes
            print(
                method,
                ms,
                [
                    (
                        m["stats"]["accepted"],
                        m["realigned"]["accepted"],
                        m["stats"]["open"],
                    )
                    for m in modes.values()
                ],
            )
        write(GRADES / f"{method}-mfa.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "step", choices=("plan", "download", "prep", "score", "direct", "student")
    )
    p.add_argument(
        "--methods", nargs="+", default=["direct", "staged", "rapid", "acoustic"]
    )
    args = p.parse_args()
    if args.step in ("direct", "student"):
        from .compact import main

        main(args.step, ["mfa"], 0.1)
    elif args.step == "score":
        score(args.methods)
    else:
        data = plan()
        if args.step == "download":
            transfers(data)
        if args.step == "prep":
            prep(data)
