"""Open Yap held-out conversation mixes. Keep native word times and simultaneous speech."""

import hashlib
import json
import io
import tarfile
import wave
from collections import Counter
from pathlib import Path

import numpy as np

from matchbox.vocabulary import LABEL, words
from scripts.nv_select import NEAR
from .fetch_fresh import FILES, FOLDER, SUMS, checksum
from .shared import C20, digest, read, write

INDEX = FOLDER / "mixes.json"


def decode(raw):
    import soundfile as sf
    from scipy.signal import resample_poly

    # Process 10 s blocks with a 30 ms halo on each side. Block starts align
    # to the decimator phase. No interim file of native-rate samples is needed.
    with sf.SoundFile(io.BytesIO(raw)) as stream:
        assert stream.samplerate == 48000 and stream.channels == 1
        n = stream.frames
        output = np.empty((n+2)//3, dtype="<i2")
        for j in range(0, n, 480000):
            left = max(0, j-1440)
            end = min(n, j+480000)
            stream.seek(left)
            pcm = stream.read(min(n, end+1440)-left, dtype="float32")
            y = resample_poly(pcm,1,3,window=("kaiser",8.6))
            dst = output[j//3:(end+2)//3]
            trim = (j-left)//3
            dst[:] = np.rint(32768*y[trim:trim+len(dst)]).clip(-32768,32767)
        return output


def track(src, meta, side):
    uid = meta["conversation_id"]
    file = src.getmember(uid+"."+side+".flac")
    assert file.isfile() and 0 < file.size < 600_000_000
    z = decode(src.extractfile(file).read())
    assert abs(len(z) - round(meta["duration_seconds"]*16000)) <= 2
    return z


def annotations(meta):
    events, similar = [], []
    for side in "ab":
        script = meta["transcripts"][side]
        tokens = script["words"]
        for i, item in enumerate(tokens):
            ts = words(item["word"].replace("’","'"))
            a, b = (int(round(1000*item[k])) for k in ("start", "end"))
            if NEAR.intersection(ts) and b>a:
                similar.append([a,b])
            for w in ts:
                if w not in LABEL:
                    continue
                assert len(ts)==1 and a < b
                start = max(0, i-8)
                end = min(i+9, len(tokens))
                # Keep short context for an independent forced alignment on this channel only.
                # The model receives the uninterrupted two-speaker mix without any annotations.
                left = max(0, int(tokens[start]["start"]*1000)-280)
                right = int(tokens[end-1]["end"]*1000)+280
                events.append(dict(word=w, label=LABEL[w], times=[a,b], side=side,
                                   window=[left,right],
                                   context=" ".join(words(" ".join(t["word"] for t in tokens[start:end])
                                                          .replace("’","'")))))
    return sorted(events,key=lambda e:e["times"][0]), sorted(similar)


def main():
    from pocketsphinx import Decoder
    from ..phone_alignment import SETTINGS, isolate
    decoder = Decoder(**SETTINGS)
    if INDEX.exists():
        meta = read(INDEX)
        assert meta["script"] == digest(Path(__file__))
        for r in meta["rows"]:
            with wave.open(r["path"]) as f:
                assert hashlib.sha256(f.readframes(f.getnframes())).hexdigest() == r["sha256"]
        print("Reused", len(meta["rows"]), "conversations")
        return
    old = {json.loads(line)["sha256"] for split in ("train", "dev", "test")
           for line in (C20.parent / (split + ".jsonl")).read_bytes().splitlines()}
    rows = []
    counts = Counter()
    for filename, h in zip(FILES,SUMS,strict=True):
        path = FOLDER / filename
        assert checksum(path) == h
        with tarfile.open(path) as src:
            for file in src.getmembers():
                if not file.name.endswith(".json"):
                    continue
                meta = json.load(src.extractfile(file))
                uid = meta["conversation_id"]
                assert file.name==uid+".json" and len(uid)==17 and uid.startswith("conv_")
                assert set(uid[5:])<=set("0123456789abcdef")
                events,near=annotations(meta)
                channels={side:track(src,meta,side) for side in "ab"}
                for j,e in enumerate(events):
                    pcm=channels[e["side"]]
                    a,b=e["window"]
                    local=pcm[a*16:b*16]
                    p,why=isolate(decoder,pcm,e["word"],*e["times"])
                    e.update(first=p,quality=why)
                    counts[e["word"]]+=1
                    np.save(FOLDER/f"{uid}-{j:02d}.npy",local,allow_pickle=False)
                a,b=channels.values()
                assert len(a)==len(b)
                mix=((a.astype(np.int32)+b.astype(np.int32))//2).astype("<i2")
                del channels,a,b
                sha=hashlib.sha256(mix).hexdigest()
                assert sha not in old
                old.add(sha)
                output=FOLDER/(uid+".wav")
                with wave.open(str(output), "wb") as dest:
                    dest.setparams((1,2,16000,len(mix),"NONE","not compressed"))
                    dest.writeframes(mix.tobytes())
                print(uid,round(len(mix)/16000,1),"seconds",len(events),"targets")
                rows.append(dict(id=uid, sha256=sha, path=str(output), samples=len(mix),
                                 events=events, near=near, recording=uid,
                                 speakers=sorted(s["speaker_id"] for s in meta["speakers"].values())))
    assert len(rows)==16 and sum(counts.values())==22
    write(INDEX,dict(shards=list(SUMS),script=digest(Path(__file__)),rows=rows))
    print(len(rows), "conversations",sum(r["samples"] for r in rows)/57600000,"hours", counts)


if __name__ == "__main__":
    main()
