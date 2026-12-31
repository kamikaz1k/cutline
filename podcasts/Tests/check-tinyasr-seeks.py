"""Cold seeks on the listener sample. Supply start offsets, never labels, to the player."""
import json
from pathlib import Path
import subprocess

clips = json.loads(Path(__file__).with_name("PodcastMix.labels.json").read_bytes())
target = [(round(w["start"] * 1000), round(w["end"] * 1000)) for c in clips for w in c["events"]]
clean = [round((c["end"] + c["start"]) * 500) for c in clips if not c["events"]]
times = [a for a, _ in target] + [a-1000 for a, _ in target] + clean + [50960]
exe = Path("artifacts/podcasts/tinyasr/macosx/FullPlayerCheck")
data = json.loads(subprocess.check_output([exe, "podcasts/App/Resources/PodcastMix.wav", "--tiny-seek",
                                           *[f"{t/1000:.3f}" for t in times]], timeout=100))
assert len(data) == len(times) == 21
for time, r in zip(times, data):
    assert r["rate"] == 16000 and r["peakBlocks"] <= 25
    # The stop limit is checked at the next complete 400 ms block. For a
    # near-start seek the source clock begins at zero before the first output.
    warm = min(1600, time)
    returned = min(50970-time, 1600 + (-warm) % 400)
    assert r["frames"] == returned * 16, (time, r["frames"])
    assert r["segments"][0]["engine"] == "TinyASR" and r["segments"][0]["lookaheadMS"] == 3000
    assert all(0 <= a < b <= returned for a, b in r["replacements"])
for i, shift in enumerate([0, 1000]):
    batch = data[i*len(target):(i+1)*len(target)]
    whole = sum(any(x <= shift and b-a+shift <= y for x, y in r["replacements"])
                for r, (a, b) in zip(batch, target))
    print(f"Seek {shift} ms before a marked word · {whole}/{len(target)} fully covered")
clean_hits = sum(bool(r["replacements"]) for r in data[2*len(target):-1])
print(f"{clean_hits}/{len(clean)} clean midpoints interrupted. All {len(times)} seeks preserved the playback clock.")
assert data[-1]["frames"] == 160
