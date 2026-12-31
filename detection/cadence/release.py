"""Make a local, allowlisted, aggregate-only draft. This module has no upload step."""

import csv
import io
import re
import zipfile
from pathlib import Path

from .export import CSV, save
from .history import previous_audio
from .paths import BUDGETS, OUT, digest, read
from .report import GRIDS, load
from .podcast import PUBLIC_LINKS
from .story import DRAFT, PUBLIC, RESULT, SOURCE, build, check_public

ZIP = DRAFT.with_suffix(".zip")
FILES = (
    "article.md",
    "space/README.md",
    "space/index.html",
    "space/METHODS.md",
    "space/aggregate.csv",
    "space/checks.csv",
    "space/metric.py",
)
FORBIDDEN = {
    "speaker",
    "id",
    "speaker_id",
    "clip",
    "file",
    "path",
    "audio",
    "recording",
    "sha256",
    "transcript",
}
DOC_LINKS = (
    *PUBLIC_LINKS,
    "https://github.com/kamikaz1k/cutline/blob/master/docs/podcast-playback.csv",
    "https://huggingface.co/TelegramMessenger/TinyASR",
    "https://github.com/dkaraush/tinyasr",
    "https://huggingface.co/kamikaz1k/cutline-pods",
    "https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h",
    "https://huggingface.co/sahilmahendrakar/Earlybird-29M",
    "https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b",
    "https://huggingface.co/mlx-community/nemotron-3.5-asr-streaming-0.6b",
    "https://huggingface.co/datasets/timtsapras23/SPARC",
    "https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv",
)


def checks(study):
    from .bird_report import verified_pairs
    from .robustness import EXTRA

    rows = []
    old = previous_audio("test")

    def add(name, grid, ms, role, shift, r):
        errs = r.get("unmatchedByTick", r)
        n = 116 if name == "joined" else 938
        assert r.get("words", n) == n and r["accepted"] <= n
        rows.append(
            {
                "study": name,
                "edit_ms": grid,
                "delay_ms": ms,
                "role": role,
                "offset_ms": shift,
                "targets": n,
                "on_time": r["accepted"],
                "whole_word": r["full"],
                "fully_audible": r["open"],
                "residual_after_phone_ms": r["pastMS"],
                "ordinary_fp": errs["ordinary"],
                "soundalike_fp": errs["confusable"],
            }
        )

    d = study["shifted"]
    for g in GRIDS:
        for ms in BUDGETS:
            add("joined", g, ms, "prior", None, old[g][ms])
            for role in ("fast", "thin", "slow"):
                live = study["continuity"]["results"][str(g)][str(ms)][role]
                add("joined", g, ms, role, None, live)
                variants = d["results"][str(g)][str(ms)][role]
                for shift, r in zip(d["offsets"], variants["alerts"], strict=True):
                    add("shifted", g, ms, role, shift, r)
    for grid, group in verified_pairs().items():
        for key, tag in (("adaptive", "adaptive"), ("batch", "adaptive-batch")):
            for shift, r in zip(d["offsets"], group[key]["alerts"], strict=True):
                add("shifted", int(grid), 100, tag, shift, r)
    extra = read(EXTRA)
    for ms, group in extra["results"].items():
        for tier in ("strict", "matched"):
            for role in ("fast", "slow"):
                for shift, r in zip(d["offsets"], group[tier][role]["alerts"], strict=True):
                    add("shifted", 10, int(ms), role + "-" + tier, shift, r)
            add(
                "joined",
                10,
                int(ms),
                "fast-" + tier,
                None,
                study["live"]["results"]["10"][ms][tier],
            )
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def validate_csv(text, n):
    rows = list(csv.DictReader(io.StringIO(text)))
    assert len(rows) == n and not FORBIDDEN.intersection(rows[0])
    identifiers = set()
    for r in rows:
        assert int(r["on_time"]) <= int(r["targets"])
        key = tuple(r.get(k) for k in ("study", "edit_ms", "delay_ms", "role", "offset_ms"))
        assert key not in identifiers
        identifiers.add(key)
        for x in r.values():
            if x and (
                x[0] in "=@+"
                or (x[0] == "-" and not re.fullmatch(r"-[0-9]+(?:\.[0-9]+)?(?:e-?\d+)?", x))
            ):
                raise ValueError("Unsafe CSV value")
    return rows


def cross_check(files):
    a = validate_csv(files["space/aggregate.csv"], 66)
    b = validate_csv(files["space/checks.csv"], 166)
    keys = (
        "on_time",
        "whole_word",
        "fully_audible",
        "residual_after_phone_ms",
        "ordinary_fp",
        "soundalike_fp",
    )
    rows = {(r["edit_ms"], r["delay_ms"], r["role"]): r for r in a}
    n = 0
    for r in b:
        if r["study"] == "shifted" and r["offset_ms"] == "0":
            if r["role"] == "adaptive-batch":
                continue
            if r["role"] == "adaptive":
                assert r["delay_ms"] == "100"
                label = "prior"
            else:
                label = r["role"] if "-" in r["role"] else r["role"] + "-primary"
            q = rows[r["edit_ms"], r["delay_ms"], label]
            assert all(float(q[k]) == float(r[k]) for k in keys)
            n += 1
    assert n == 32
    for r in a:
        ref = rows[r["edit_ms"], r["delay_ms"], "prior"]
        assert int(r["within_both_limits"]) == int(
            all(int(r[k]) <= int(ref[k]) for k in ("ordinary_fp", "soundalike_fp"))
        )
        if r["role"].startswith("fast-"):
            assert int(r["gained"]) - int(r["lost"]) == int(r["on_time"]) - int(ref["on_time"])


def vet(files):
    if set(files) != set(FILES):
        raise ValueError("Unexpected release file")
    description = re.search(r"^short_description: (.+)$", files["space/README.md"], re.MULTILINE)
    if not description or not 1 <= len(description[1].strip()) <= 60:
        raise ValueError("The Hugging Face Space description must fit in 60 characters")
    for name, text in files.items():
        check_public(text)
        if "@@" in text or "\x00" in text:
            raise ValueError("Unexpected placeholder or non-text data")
        if name.endswith(".md"):
            links = re.findall(r"\]\(([^)]*)\)", text)
            if any(u not in DOC_LINKS and "space/" + u not in FILES for u in links):
                raise ValueError("Unexpected link in public document")
        if name.endswith(".html"):
            # Only direct reader navigation to the reviewed setup and results is allowed.
            static = text
            for url in PUBLIC_LINKS:
                anchor = f'<a href="{url}" target="_blank" rel="noopener noreferrer">'
                if static.count(anchor) != 1:
                    raise ValueError("Missing or repeated player link")
                static = static.replace(anchor, '<a href="#top">')
            if re.search(
                r"(?:https?:|<form|<audio|<object|<iframe|<embed|fetch\(|XMLHttpRequest|navigator\.|WebSocket|<link\b|\bsrc\s*=)",
                static,
                re.IGNORECASE,
            ):
                raise ValueError("Unexpected network surface in static page")
            refs = re.findall(r'href="(.*?)"', static)
            assert all(r.startswith("#") or "space/" + r in FILES for r in refs)
    cross_check(files)


def archive(files, dest):
    vet(files)
    with zipfile.ZipFile(dest, "w") as z:
        for name in FILES:
            file = zipfile.ZipInfo(name, (2026, 12, 29, 0, 0, 0))
            file.external_attr = 0o100644 << 16
            z.writestr(file, files[name].encode(), compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(dest) as z:
        assert z.namelist() == list(FILES) and z.testzip() is None
        reopened = {name: z.read(name).decode() for name in FILES}
        assert reopened == files
        vet(reopened)


def space_card():
    # The source links to the checked-in exports. On the Hub all files are siblings.
    return (SOURCE / "space.md").read_text().replace(
        "](../../output/cutline-huggingface/space/", "]("
    )


def main():
    from .reader import draft

    _, study = load()
    metric = read(OUT / "metric.json")
    assert metric["source"] == digest(RESULT) and metric["metric"] == digest(SOURCE / "metric.py")
    assert len(metric["results"]) == 6
    build()
    assert save() == 66
    story = draft()
    files = {
        "article.md": story,
        "space/README.md": space_card(),
        "space/METHODS.md": (SOURCE / "methods.md").read_text(),
        "space/index.html": PUBLIC.read_text(),
        "space/metric.py": (SOURCE / "metric.py").read_text(),
        "space/aggregate.csv": CSV.read_text(),
        "space/checks.csv": checks(study),
    }
    vet(files)
    for name, text in files.items():
        (DRAFT / name).write_text(text)
    archive(files, ZIP)
    Path("docs/CUTLINE_STORY.md").write_text(
        story.rstrip() + "\n\n---\n\n## Project notebook\n\n"
        "[Podcast playback](PODCAST_PLAYBACK.md) · [TinyASR experiments](TINYASR.md) · [First prototype](RESULTS.md) · [MatchboxNet](MATCHBOX_RESULTS.md) · [Podcast training](PODCAST_RESULTS.md) · [Recognizing and compressing](DETECTION_RESULTS.md) · [First phoneme](DETECTION_FIRST_SOUND.md) · [Phone comparison](../podcasts/Comparison.md) · [Stock Earlybird](EARLYBIRD.md) · [Adaptation](EARLYBIRD_LOCAL.md) · [Second classifier](EARLYBIRD_RECOVERY.md) · [Intermediate layers](EARLYBIRD_FEATURES.md) · [First Nemotron tune](NEMOTRON_FINETUNE.md) · [20 ms results](CADENCE20.md) · [All tables](CADENCE20_TABLES.md) · [Release recommendation](HUGGING_FACE.md)\n"
    )
    print("Verified local draft", ZIP, ZIP.stat().st_size, "bytes", len(files), "allowlisted files")


if __name__ == "__main__":
    main()
