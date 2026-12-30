"""Verify the 30 preselected E02 outcomes before exposing aggregate counts."""

import hashlib
import json

ARMS = ("labels", "original", "rapid", "both", "features")
TIERS = ("primary", "strict")
DELAYS = (100, 250, 500)


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(summary, selection, limits):
    """Strip scores down to counters. No speech, identifiers or file paths."""
    if len(summary["results"]) != 30 or len(selection["settings"]) != 30:
        raise ValueError("Incomplete E02 comparison")
    settings = {(v["name"], v["ms"], v["tier"]): v for v in selection["settings"]}
    output = {str(ms): {tier: {} for tier in TIERS} for ms in DELAYS}
    for row in summary["results"]:
        ms, tag, tier = row["ms"], row["tag"], row["tier"]
        arm, epoch = tag.split("-")
        if (
            arm not in ARMS
            or epoch not in ("4", "6")
            or tier not in TIERS
            or ms not in DELAYS
        ):
            raise ValueError("Unknown E02 setting")
        key = (tag, ms, tier)
        if key not in settings or arm in output[str(ms)][tier]:
            raise ValueError("Repeated or unregistered setting")
        rule = settings.pop(key)
        chosen = rule == selection["primary"][str(ms)]
        s = row["stats"]
        metrics = {
            k: s[k]
            for k in ("accepted", "full", "open", "ordinary", "confusable", "unmatched")
        }
        if any(type(x) is not int or x < 0 for x in metrics.values()) or s["n"] != 938:
            raise ValueError("Invalid E02 totals")
        if s["full"] > s["accepted"] or s["accepted"] + s["open"] > s["n"]:
            raise ValueError("Inconsistent target counts")
        goal, ordinary, confusable = limits[str(ms)]
        within = s["ordinary"] <= ordinary and s["confusable"] <= confusable
        meets = within and s["accepted"] * 100 >= 95 * goal
        if row["focus"] != chosen or row["within"] != within or row["retain"] != meets:
            raise ValueError("Stale E02 selection or incorrect threshold check")
        output[str(ms)][tier][arm] = dict(
            metrics,
            epoch=int(epoch),
            chosen=int(chosen),
            within=int(within),
            retained=int(meets),
        )
        # Each paired record is relative to the same incumbent on its own clock.
        change = row["change"]
        untouched = s["open"] + change["net"]
        if (
            not 0 <= untouched <= 938 - goal
            or output[str(ms)].setdefault("referenceOpen", untouched) != untouched
            or s["accepted"] - change["netPass"] != goal
            or s["ordinary"] - change["ordinary"] != ordinary
            or s["confusable"] - change["confusable"] != confusable
        ):
            raise ValueError("Incumbent counts disagree across paired comparisons")
    for key, entry in output.items():
        if (
            any(set(entry[t]) != set(ARMS) for t in TIERS)
            or sum(m["chosen"] for m in entry["primary"].values()) != 1
            or any(m["chosen"] for m in entry["strict"].values())
        ):
            raise ValueError("Each delay must have exactly one prespecified finalist")
        entry["goal"] = limits[key][0]
    return output


def verified(base, limits):
    result = base / "results" / "summary.json"
    if not result.is_file():
        return None
    summary = read(result)
    path = base / "selection.json"
    if (
        sha(path) != summary["selection"]
        or sha(path) != path.with_suffix(".sha256").read_text().strip()
    ):
        raise ValueError("Development selection changed")
    data = summarize(summary, read(path), limits)
    for row in summary["results"]:
        filename = f"{row['tag']}-{row['ms']}-{row['tier']}.json"
        file = result.parent / filename
        if (
            filename != row["file"]
            or sha(file) != row["sha256"]
            or read(file)["stats"] != row["stats"]
        ):
            raise ValueError("E02 scores do not match the underlying test replay")
    return data


def runtime(base, report):
    """Use single-stream timing only, on the same 91 isolated clips for each path."""
    root = base.parents[2]
    paired = root / "artifacts/podcasts/paired"
    result = {}
    for method, stem, phone in (
        ("staged", "NemoStream", 9.2),
        ("rapid", "NemoRapid", 3.6),
    ):
        bins = read(paired / (stem + ".json"))
        if (paired / (stem + ".bin")).stat().st_size != bins["size"]:
            raise ValueError("Unexpected phone model size")
        samples = [
            report["cells"][tag + "-500-app"][method]["stats"]
            for tag in ("held", "other")
        ]
        audio = sum(s["hours"] for s in samples) * 3600
        elapsed = sum(s["seconds"] for s in samples)
        if abs(audio - 431.42) > 0.001 or elapsed <= 0:
            raise ValueError("Wrong set for active device timing")
        result[method] = {
            "size": bins["size"],
            "mac": round(audio / elapsed, 2),
            "phone": phone,
        }
    direct = read(base / "fresh/serial-direct-500.json")
    pilot = root / "models/detection/earlybird-pilot"
    previous = base.parent / "earlybird-recovery"
    folder = previous / ("work-" + read(previous / "training.json")["recipe"][:12])
    files = (pilot / "run-05.npz", pilot / "speech-05.npz", folder / "direct-06.npz")
    if [sha(f) for f in files] != direct["weights"]:
        raise ValueError("Earlybird weights changed")
    verify_replay(direct, report, "direct")
    result["direct"] = {
        "size": sum(p.stat().st_size for p in files),
        "mac": serial_speed(direct),
    }
    if "student" in report["cells"]["old-500-app"]:
        path = root / "models/detection/earlybird-e02"
        bundle = read(path / "detector.json")
        if bundle["selection"] != sha(base / "selection.json"):
            raise ValueError("Different compact selection")
        selection = read(base / "selection.json")
        for ms in DELAYS:
            name = bundle["rules"][str(ms)]["name"]
            trial = read(base / f"fresh/serial-{name}-{ms}.json")
            if trial["name"] != name or trial["ms"] != ms or trial["hop"] != 20:
                raise ValueError("Wrong compact timing")
            exported = bundle["models"][name]
            if (
                selection["primary"][str(ms)]["name"] != name
                or selection["files"][name] != trial["weights"]
                or exported["files"]["head.npz"]["sha256"] != trial["weights"][1]
            ):
                raise ValueError("Serial run does not match the selected weights")
            verify_replay(trial, report, "student")
            if (
                sum(f["bytes"] for f in exported["files"].values())
                != exported["weightsBytes"]
            ):
                raise ValueError("Wrong compact size")
            for fname, meta in exported["files"].items():
                if sha(path / name / fname) != meta["sha256"]:
                    raise ValueError("Compact weights changed")
            result["student" + str(ms)] = {
                "size": exported["weightsBytes"],
                "mac": serial_speed(trial),
                "mismatched": sum(
                    trial[t]["alerts"]["appEditDiff"] for t in ("held", "other")
                ),
            }
    return result


def verify_replay(trial, report, method):
    """Match serial timing to the published zero-offset audio and decisions."""
    for tag in ("held", "other"):
        results = trial[tag]
        expected = report["cells"][f"{tag}-{trial['ms']}-app"][method]["stats"]
        # Timing of a saved batched pass can differ from a fresh serial measurement.
        metrics = (
            "n",
            "hours",
            "accepted",
            "full",
            "open",
            "extra",
            "edits",
            "outsideMS",
        )
        if any(results["batch"]["app"][k] != expected[k] for k in metrics):
            raise ValueError("Serial reference disagrees with the published results")
        comparison = results["alerts"]
        if (
            not 0
            <= comparison["same"]
            <= min(comparison["serial"], comparison["batch"])
        ):
            raise ValueError("Inconsistent serial alert counts")
        if comparison["appEditDiff"] == 0 and any(
            results["serial"]["app"][k] != expected[k]
            for k in ("hours", "open", "edits", "outsideMS")
        ):
            raise ValueError("Different playback despite matching edits")


def serial_speed(trial):
    t = trial["timing"]
    if (
        abs(t["audio"] - 431.42) > 0.001
        or abs(t["audio"] / t["seconds"] - t["speed"]) > 1e-6
    ):
        raise ValueError("Inconsistent compact replay duration")
    return round(t["speed"], 2)
