"""Build separate private listening and audio-free reading editions of the study."""

import argparse
import json
import re
from pathlib import Path

from .artifacts import LOCK, locked
from .paths import BUDGETS, OUT, ROOT, digest, read

SOURCE = Path(__file__).parent
DRAFT = Path("output/cutline-huggingface")
RESULT = OUT / "comparison.json"
PRIVATE = ROOT / "story.html"
PUBLIC = DRAFT / "space/index.html"
FIELDS = ("accepted", "full", "open", "ordinary", "confusable", "unmatched")


def compact(doc):
    """Public interface uses only aggregate numbers, with explicit field names."""
    out = {}
    for grid in ("10", "20"):
        out[grid] = {}
        for ms in map(str, BUDGETS):
            group = out[grid][ms] = {}
            for label, record in doc["results"][grid][ms].items():
                assert re.fullmatch(r"prior|old|(fast|thin|slow)-(strict|primary|matched)", label)
                raw = record["stats"]
                assert raw["n"] == 938
                item = group[label] = {k: raw[k] for k in FIELDS}
                assert all(type(x) is int and 0 <= x <= 938 for x in item.values())
                if label.startswith("fast-"):
                    summary = item["versus"] = {}
                    for tag in ("prior", "old", "thin", "slow"):
                        diff = record["versus"][tag]
                        ci = diff.get("intervals", {}).get("targets", {}).get("passPP")
                        if ci:
                            assert len(ci) == 2
                            ci = [round(float(v), 3) for v in ci]
                        summary[tag] = {
                            "addedPass": int(diff["addedPass"]),
                            "lostPass": int(diff["lostPass"]),
                            "ci": ci,
                        }
            assert len(group) == 11
            for k, item in group.items():
                for tag, pair in item.get("versus", {}).items():
                    other = tag + k[4:] if tag in ("thin", "slow") else tag
                    assert item["accepted"] - group[other]["accepted"] == (
                        pair["addedPass"] - pair["lostPass"]
                    )
    return out


def inline(values):
    return json.dumps(values, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")


def check_public(text):
    """Fail closed on accidental transfer of the private player or machine metadata."""
    if len(text.encode()) > 160000:
        raise ValueError("Unexpected size for an aggregate document")
    forbidden = (
        "data-cutline-private",
        "makePlayer",
        "AudioContext",
        "atob(",
        'samples":',
        "CUTAUDIO",
        'id="listen"',
        "listenTip",
        "listen.wav",
        "data:audio",
        "data:video",
        "data:application",
        "<audio",
        "<iframe",
        "<video",
        "data:image",
        ".wav",
        ".npz",
        ".npy",
        "weights/",
        "http:",
        "file:/",
        "127.0.0.",
        "tailscale",
        ".ts.net",
        "modal.com/apps/",
        "localhost",
        "/users/",
        "/home/",
        "/tmp/",
        "artifacts/",
        "apikey",
        "token_id",
        "token_secret",
    )
    tailnet = r"\b100\.(?:6[4-9]|[78]\d|9\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b"
    if any(s.lower() in text.lower() for s in forbidden) or re.search(tailnet, text):
        raise ValueError("A private or local reference is present")
    if re.search(r"[A-Za-z0-9_+/=-]{90,}|[0-9a-f]{64}|\b(?:ap|vo|ak)-[\w-]{12,}", text):
        raise ValueError("Found opaque data in release candidate")


def page(doc, findings, private=False, *, full=True):
    from .reader import draft, render
    from .podcast import player_panel

    def source(name):
        return (SOURCE / name).read_text()

    css = source("story.css") + "\n" + source("reader.css") + "\n" + source("compare.css")
    compare = source("compare.html")
    js = source("compare.js")
    demo = None
    if private:
        from .examples import examples
        from .mix import player

        demo = player()
        css += "\n" + source("trial.css")
        js = source("listening.js") + "\n" + source("trial.js") + "\n" + js
        js += f"\ntryPairs({inline(examples())});\n"
        assert len(demo["scores"]) == 2
    else:
        compare = "\n".join(line for line in compare.splitlines() if 'id="listenTip"' not in line)
        audio_start = css.index("\n.listening{background:")
        css = css[:audio_start] + "\n" + css[css.index("@media(max-width:750px)", audio_start) :]
        assert ",@media" not in css and ".history li{" in css and "th:first-child{" in css
        js = js.replace(
            "const controller = mix ? makePlayer(mix) : null;", "const controller = null;"
        )
    payload = compact(doc)
    js += f"\nstartComparison({inline(payload)},{inline(demo)});\n"
    slots = {
        "CSS": css + "\n" + source("podcast.css"),
        "PODCAST": player_panel(),
        "SCRIPT": js,
        "COMPARE": compare,
        "FINDINGS": findings,
        "ARTICLE": render(draft()) if full else "",
        "STORY": "#article" if full else "#path",
        "READ": '<p class="jump"><a href="#article">Read the full story →</a></p>' if full else "",
        "LISTEN": source("listening.html") if private else "",
        "LINK": '<a href="#listen">Listen</a>' if private else "",
        "ATTR": " data-cutline-private" if private else "",
    }
    text = re.sub(r"@@([A-Z]+)@@", lambda m: slots[m.group(1)], source("story.html"))
    assert "@@" not in text and text.count("<script>") == text.count("</script>") == 1
    if private:
        assert 2_870_000 < len(text.encode()) < 3_000_000
    else:
        check_public(text)
    return text


def verify_story(doc):
    """Editorial copy is specific to this locked benchmark, including its timing example."""
    assert doc["lock"] == digest(LOCK)
    for ms, counts in zip(BUDGETS, [(102, 156), (597, 602), (741, 700)], strict=True):
        group = doc["results"]["10"][str(ms)]
        assert tuple(group[k]["stats"]["accepted"] for k in ("prior", "fast-primary")) == counts
        assert group["fast-primary"]["versus"]["prior"]["withinAll"]
    example = read(OUT / "grid10-100-fast-primary.json")["words"]
    assert (
        sum(
            w["accepted"]
            and w["t"] - w["a"] == 200
            and w["p"] - w["a"] == 130
            and abs(w["latency"] - 208) < 0.0001
            for w in example
        )
        == 5
    )
    check = read(OUT / "verified.json")
    assert check["source"] == digest(RESULT) and check["training"]["steps"] == 6612


def build(preview=False):
    locked()
    doc = read(RESULT)
    verify_story(doc)
    from .findings import stress

    findings = stress(preview)
    for private, dest in [(True, PRIVATE), (False, PUBLIC)]:
        if preview:
            dest = ROOT / ("story-preview.html" if private else "preview-public.html")
        text = page(doc, findings, private, full=not preview)
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_text(text)
        print(dest, dest.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    build(parser.parse_args().preview)
