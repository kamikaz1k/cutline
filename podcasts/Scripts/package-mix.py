"""Verify the three aligned WAVs and package a private offline listening test."""
from array import array
import json
from pathlib import Path
import sys
import wave
import zipfile

root = Path(__file__).resolve().parents[2]
resources = root / "podcasts/App/Resources"
dest = root / "artifacts/podcasts"
labels = json.loads((root / "podcasts/Tests/PodcastMix.labels.json").read_text())
source = resources / "PodcastMix.wav"
files = [dest/"PodcastMix-Bleep.wav", dest/"PodcastMix-Mute.wav", source]
rate = 16000


def read(path):
    with wave.open(str(path),"rb") as audio:
        n = audio.getnchannels()
        assert n in (1,2) and audio.getframerate() == rate and audio.getsampwidth() == 2
        values = array("h",audio.readframes(audio.getnframes()))
        if sys.byteorder != "little": values.byteswap()
        if n == 2: assert values[::2] == values[1::2]
        return values[::n]


bleep, mute, original = map(read,files)
assert len(bleep) == len(mute) == len(original) == 815520
positions = []
for s in labels:
    a,b = [round(s[k]*rate) for k in ("start","end")]
    if not s["events"]:
        assert bleep[a:b] == original[a:b] == mute[a:b], "A control clip changed"
    for word in s["events"]:
        x,y = [round(word[k]*rate) for k in ("start","end")]
        assert not any(mute[x:y]) and any(bleep[x:y]) and any(original[x:y]), "Missing an edit"
        positions.append(f"{word['start']:.2f}")
assert len(positions) == 8
notes = (
    "Cutline Pods · Real podcast mix\n\n"
    "Three synchronized versions of the same 50.97 seconds. The original contains explicit language. "
    "Play Bleep and Mute first. The clips come from separate recordings and were not part of one conversation.\n\n"
    "The two filtered versions were rendered on a Mac using the episode player’s rolling Apple Speech path. "
    "The detector receives only the audio. Reference labels are used for verification after rendering. "
    "On-device detection may produce slightly different boundaries. This demo does not guarantee perfect filtering.\n\n"
    "Reference word starts in seconds\n" + "  ·  ".join(positions) + "\n\n"
    + (resources/"PodcastSources.txt").read_text()
)
path = dest/"Cutline-Listening-Mix.zip"
with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    z.writestr("Listening notes.txt",notes)
    for file,name in zip(files,["01 Bleep.wav","02 Mute.wav","03 Original (explicit).wav"]):
        z.write(file,name)
with zipfile.ZipFile(path,"r") as z:
    assert z.testzip() is None
print(path,"verified",len(positions),"targets and",len(labels)-len(positions),"clean passages")
