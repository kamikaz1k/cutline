"""Make a local, labeled listening fixture from existing speech without model outputs."""
import array
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
import wave

root = Path(__file__).resolve().parents[2]
corpus = root / "artifacts/matchbox"
source = corpus / "podcast/test/index.jsonl"
app = root / "podcasts/App/Resources"
checks = root / "podcasts/Tests"
# Frozen by speech content, duration, distinct source and alignment. Never filter by score.
picks = [4333, 6828, 10529, 2444, 10193, 1153, 7219, 5740, 545, 9736, 2700, 1518]
manifest = source.read_bytes()
if hashlib.sha256(manifest).hexdigest() != "e61cf5b2cb99fe3dd0bcb731627a2a148fa416c057bcfd3503c7d0fc6f8d3de6":
    raise ValueError("Test manifest changed. Review the listening selection first.")
rows = list(map(json.loads, manifest.splitlines()))
with (corpus / "public/naturalvoices/audio_license.csv").open() as f:
    tags = {doc.strip(): label.strip() for doc, label in list(csv.reader(f))[1:] if doc}
rate = 16_000
fade = round(rate * .012)
pause = round(rate * .32)
pcm = array.array("h", [0]) * round(rate*.15)
labels = []
seen = set()
credits = []
for row_idx in picks:
    row = rows[row_idx]
    path = (source.parent / row["audio"]).resolve()
    recording = row["recording"]
    if (row["split"] != "test" or not row["agreement"] or recording in seen or
            tags.get(recording) != "cc-by" or not path.is_relative_to((corpus / "naturalvoices/raw").resolve())):
        raise ValueError("Unexpected source, duplicate or unconfirmed rights tag")
    seen.add(recording)
    with wave.open(str(path),"rb") as f:
        assert (f.getnchannels(),f.getframerate(),f.getsampwidth()) == (1,rate,2)
        raw = f.readframes(f.getnframes())
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("Source audio changed")
        data = array.array("h",raw)
        if sys.byteorder != "little": data.byteswap()
    start = len(pcm)/rate
    rms = math.sqrt(sum(x*x for x in data) / len(data))
    peak = max(map(abs,data))
    if rms < 8: raise ValueError("Silent clip")
    gain = min(3.0,29500/peak,3400/rms)
    pcm.extend(round(x*gain*min(1,i/fade,(len(data)-1-i)/fade)) for i,x in enumerate(data))
    end = len(pcm)/rate
    events = [dict(start=start+w["start"],end=start+w["end"],word=w["word"]) for w in row["events"]]
    labels.append(dict(source=path.stem,start=start,end=end,events=events,gain=gain))
    credits.append(f"{int(start)//60}:{int(start)%60:02d}  {path.stem}")
    pcm.extend([0]*pause)
if sys.byteorder != "little": pcm.byteswap()
with wave.open(str(app/"PodcastMix.wav"),"wb") as out:
    out.setparams((1,2,rate,len(pcm),"NONE","not compressed"))
    out.writeframes(pcm.tobytes())
# The labeled answer key is deliberately outside the app.
checks.mkdir(exist_ok=True,parents=True)
(checks/"PodcastMix.labels.json").write_text(json.dumps(labels,indent=2)+"\n")
(app/"PodcastSources.txt").write_text(
    "Real podcast mix\n\nTwelve separate NaturalVoices test excerpts from Du and colleagues, VC 870 h. "
    "The source table marks each audio excerpt CC BY. The mix changes levels and adds short fades and gaps. "
    "These unrelated excerpts do not form a conversation. For private listening research.\n\n"
    "https://huggingface.co/datasets/JHU-SmileLab/NaturalVoices_VC_870h\n"
    "https://github.com/Lab-MSP/NaturalVoices/blob/main/audio_license.csv\n\n"+
    "\n".join(credits)+"\n")
print("Sources",len(labels),"duration",len(pcm)/rate,"targets",sum(len(x['events']) for x in labels))
