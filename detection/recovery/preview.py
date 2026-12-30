"""Score available main checkpoints first, then check agreement with the complete audit."""

from ..bird_io import digest, read
from ..earlybird_corpus import write
from .calibrate import LOCK, locked
from .common import OUT, publish
from .decision import apply
from .evaluate import PRIMARY, SUMMARY, differences
from .grading import Corpus, adaptive
from .live import charge
from .predict import scores

EARLY = OUT / "preview.json"


def preview():
    settings = [
        s
        for s in locked()["settings"]
        if s["kind"] + "-" + s["tier"] == PRIMARY
        and (OUT / "test" / (s["net"] + ".json")).is_file()
    ]
    if not settings:
        print("No primary checkpoint has completed scoring yet.")
        return
    d = Corpus("test")
    result = {}
    numbers = {}
    current = None
    for cfg in settings:
        ms = cfg["ms"]
        if current != cfg["net"]:
            current = cfg["net"]
            second = scores("test", current)
            costs = charge(d, current)
        hits = apply(d, second, cfg)
        record = d.playback(hits, ms, adaptive(ms)["extension"], costs, details=True, check=True)
        group = {PRIMARY: {"stats": record["stats"]}}
        for k in ["adaptive", "nemotron"]:
            original = d.baseline(k, ms)
            group[k] = {"stats": original["stats"]}
            group[PRIMARY][k] = differences(original, record)
        result[str(ms)] = group
        s = record["stats"]
        change = group[PRIMARY]["adaptive"]
        print(
            ms,
            "untouched / covered / ordinary / similar",
            [s[k] for k in ("open", "accepted", "ordinary", "confusable")],
            "rescues / losses / covered rescues",
            [change[k] for k in ("rescued", "newOpen", "rescuedPass")],
            flush=True,
        )
        for key in ["open", "accepted", "ordinary", "confusable"]:
            numbers[f"preview_{ms}_{key}"] = s[key]
        for key in ["rescued", "newOpen", "rescuedPass", "ordinary", "confusable", "netPass"]:
            numbers[f"preview_{ms}_d_{key}"] = change[key]
    write(EARLY, {"lock": digest(LOCK), "results": result})
    publish(**numbers)


def verify():
    if not EARLY.is_file():
        return
    sample = read(EARLY)
    complete = read(SUMMARY)
    assert complete["lock"] == sample["lock"] == digest(LOCK)
    for ms, group in sample["results"].items():
        for key, record in group.items():
            expected = complete["results"][ms][key]
            assert record["stats"] == expected["stats"]
            if key == PRIMARY:
                for ref in ["adaptive", "nemotron"]:
                    assert all(expected[ref][metric] == v for metric, v in record[ref].items())
    print("Verified interim scores", list(sample["results"]))


if __name__ == "__main__":
    if SUMMARY.exists():
        verify()
    else:
        preview()
