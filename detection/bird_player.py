"""Generate the self-contained listening comparison from the saved local renders."""

import base64
import hashlib
import json
import wave
from pathlib import Path

from .bird_io import digest, read

BASE = Path("artifacts/detection/earlybird-pilot/listen")
REFERENCE = Path("artifacts/podcasts/paired/mix-reference.json")
TEMPLATE = Path("scripts/earlybird_listen.html")


def muted_bytes(original, cuts):
    data = bytearray(original)
    previous = 0
    for start, end in cuts:
        if not (previous <= start < end and 44 + end * 32 <= len(data)):
            raise ValueError("Invalid or overlapping mute intervals")
        data[44 + start * 32 : 44 + end * 32] = bytes((end - start) * 32)
        previous = end
    return bytes(data)


def build(recovery=False, *, tuned=False):
    track, reference = read(BASE / "cuts.json"), read(REFERENCE)
    source = Path(track["source"])
    wav = source.read_bytes()
    with wave.open(str(source)) as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (1, 16000, 2):
            raise ValueError("Expected a mono 16 kHz PCM16 track")
        pcm = f.readframes(f.getnframes())
    if (
        wav[44:] != pcm
        or reference["samples"] * 2 != len(pcm)
        or not hashlib.sha256(pcm).hexdigest() == track["pcm"] == reference["pcmSha256"]
    ):
        raise ValueError("Mix does not match the reference PCM")
    clips = []
    for c in reference["clips"]:
        # Only timings and the first character are needed for navigation.
        if len(c["events"]) > 1:
            raise ValueError("Expected one target at most per listening clip")
        e = next(iter(c["events"]), None)
        label = {"ordinary": "Clean speech", "confusable": "Similar sound"}.get(c["kind"])
        if e:
            label = e["word"][0].upper() + "•" * (len(e["word"]) - 1)
        clips.append(
            {"a": c["a"], "b": c["b"], "label": label, "target": [e["a"], e["b"]] if e else None}
        )
    edits = {}
    for delay in ("100", "250", "500"):
        edits[delay] = {}
        for method in ("earlybird", "adaptive", "nemotron"):
            edit = track["edits"][delay][method]
            expected = digest(BASE / f"{method}-{delay}.wav")
            actual = hashlib.sha256(muted_bytes(wav, edit["cuts"])).hexdigest()
            if not expected == edit["sha256"] == actual:
                raise ValueError(f"Sample mismatch at {delay} ms for {method}")
            edits[delay][method] = edit["cuts"]
    template = TEMPLATE.read_text()
    if template.count("__LOCAL_MIX__") != 1:
        raise ValueError("Expected one mix placeholder")
    payload = {"clips": clips, "edits": edits, "audio": base64.b64encode(wav).decode("ascii")}
    output = BASE / "index.html"
    checked = 9
    if recovery or tuned:
        from .recovery.calibrate import LOCK
        from .recovery.continuous import DEST
        from .recovery.evaluate import PRIMARY

        comparison = read(DEST / "mix-scores.json")
        assert digest(LOCK) == comparison["lock"] and comparison["source"] == track["pcm"]
        extra = DEST / "mix-alternatives.json"
        variants = read(extra) if extra.exists() else None
        if variants:
            assert variants["selection"] == digest(LOCK) and variants["source"] == track["pcm"]
        for delay, item in edits.items():
            methods = comparison["results"][delay]
            for key in ("adaptive", "nemotron"):
                assert methods[key]["cuts"] == item[key]
            choices = {"recovery": PRIMARY}
            if variants:
                choices.update(guarded="verifier-guarded", adaptive_limit="verifier-adaptive_limit",
                               preserve="verifier-preserve", direct="direct", wait="wait", layers="layers")
                methods = {**methods, **variants["results"][delay]}
            for key, source_key in choices.items():
                selected = methods[source_key]
                expected = digest(DEST / f"{source_key}-{delay}.wav")
                actual = hashlib.sha256(muted_bytes(wav, selected["cuts"])).hexdigest()
                if not expected == selected["audio"] == actual:
                    raise ValueError(f"Sample mismatch at {delay} ms for {key}")
                item[key] = selected["cuts"]
                checked += 1
        output = DEST / "listen.html"
    if tuned:
        from .nemotune.artifacts import LOCK as tuned_lock
        from .nemotune.artifacts import locked
        from .nemotune.policy import REFERENCES
        from .nemotune.stream import DEST as tuned_dir

        chosen = {
            str(c["ms"]): c["name"]
            for c in locked()["settings"]
            if c["tier"] == "primary" and c["name"].startswith("tuned")
        }
        trial = read(tuned_dir / "mix-scores.json")
        assert trial["lock"] == digest(tuned_lock) and trial["source"] == track["pcm"]
        payload["reference"] = {}
        for delay, item in edits.items():
            assert trial["results"][delay]["name"] == chosen[delay]
            ref = REFERENCES[int(delay)].removesuffix("-adaptive_limit")
            payload["reference"][delay] = ref
            item["prior"] = item[ref]
            for key, group in (
                ("tuned", trial["results"]),
                ("tuned-matched", trial["variants"]["matched"]),
                ("tuned-strict", trial["variants"]["strict"]),
            ):
                row = group[delay]["measured"]
                item[key] = row["cuts"]
                expected = digest(tuned_dir / f"{key}-{delay}.wav")
                actual = hashlib.sha256(muted_bytes(wav, item[key])).hexdigest()
                if not expected == actual == row["audio"]:
                    raise ValueError(f"Tuned mix changed at {delay} ms")
                checked += 1
        output = tuned_dir / "listen.html"
    encoded = json.dumps(payload, separators=(",", ":")).replace("<", r"\u003c")
    output.write_text(template.replace("__LOCAL_MIX__", encoded))
    print(
        f"Verified {checked} WAVs, {len(clips)} clips. Wrote {output} ({output.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery", action="store_true")
    parser.add_argument("--tuned", action="store_true")
    args = parser.parse_args()
    build(args.recovery, tuned=args.tuned)
