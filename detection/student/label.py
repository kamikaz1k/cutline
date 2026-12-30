"""Freeze references for the new speech without consulting a candidate detector."""

import argparse
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np

from matchbox.vocabulary import LABEL
from scripts.nv_assets import ASSETS, MODELS
from scripts.nv_label import align_targets, enable_equal_length_batches, grouped, recognizer_vote
from scripts.nv_select import targets

from ..earlybird_corpus import pcm
from .conversations import FOLDER, INDEX
from .podcasts import OUT, selected
from .shared import digest, read, write


def phone_end(worker, pcm, word, start, end):
    if start < 0 or end <= start or 16 * end > len(pcm):
        return None, "outside_clip"
    signal = np.ascontiguousarray(pcm[start*16:end*16])
    worker.stdin.write(json.dumps([word, len(signal)]).encode() + b"\n")
    worker.stdin.write(signal.tobytes())
    worker.stdin.flush()
    relative, status = json.loads(worker.stdout.readline())
    return (start + relative if relative is not None else None), status


def check_words(wave, row, decoder, aligner):
    aligned = aligner.generate(wave, text=row["text"], language="English")
    events,err = align_targets(aligned, row)
    raw = np.rint(32768*wave).astype("<i2")
    for e in events:
        a,b = round(1000*e.pop("start")),round(1000*e.pop("end"))
        phone,reason = phone_end(decoder,raw,e["word"],a,b)
        e.update(times=[a,b], first=phone, quality=reason, label=LABEL[e["word"]])
    return events,err


def vote(asr, waves, rows):
    import mlx.core as mx
    from mlx_audio.stt.models.parakeet.audio import log_mel_spectrogram
    features = [log_mel_spectrogram(mx.array(x,dtype=mx.float16),asr.preprocessor_config)
                for x in waves]
    outputs = asr.decode(mx.concatenate(features,axis=0))
    return [recognizer_vote(z,r) for z,r in zip(outputs,rows,strict=True)]


def annotations(p, sig, decoder, aligner, asr, rest):
    data = read(INDEX)
    assert sig["file"] == digest(INDEX)
    items = []
    for row in data["rows"]:
        for i,e in enumerate(row["events"]):
            w = np.load(FOLDER/f"{row['id']}-{i:02d}.npy",allow_pickle=False)
            x = w.astype(np.float32)/32768
            prompt = dict(kind="target",text=e["context"],seconds=len(x)/16000)
            check = vote(asr,[x],[prompt])[0]
            events,err=check_words(x,prompt,decoder,aligner)
            # Timing cross-check only. Always retain the provider's label and timing in the primary.
            variants = [t for t in events if t["word"]==e["word"]]
            alt = None
            if variants:
                v = min(variants,key=lambda t: abs(t["times"][0]+e["window"][0]-e["times"][0]))
                offset = e["window"][0]
                alt = dict(times=[t+offset for t in v["times"]],
                           first=v["first"]+offset if v["first"] is not None else None)
            items.append(dict(id=row["id"],index=i,original=e["times"],first=e["first"],
                              forced=alt,aligned=err is None,agrees=e["word"] in check["asr"]))
            time.sleep(rest)
    print("Continuous",len(items),"aligned",sum(r["forced"] is not None for r in items),
          "ASR matches", sum(r["agrees"] for r in items))
    write(p,dict(signature=sig,rows=items))


def podcast(index, p, sig, decoder, aligner, asr, rest):
    rows,files=selected([index])
    assert sig["file"]==files[str(index)]
    seen={}
    log=p.with_suffix(".jsonl")
    if log.exists():
        for line in log.read_bytes().splitlines():
            doc=json.loads(line)
            assert doc["signature"]==sig
            r=doc["row"]
            assert r["id"] not in seen
            seen[r["id"]]=r
    with log.open("a") as fp:
        for positive in (True,False):
            pending=[r for r in rows if (r["kind"]=="target")==positive and r["id"] not in seen]
            for batch in grouped(pending,8):
                waves=[pcm(r) for r in batch]
                results=vote(asr,waves,batch)
                for x,r,z in zip(waves,batch,results,strict=True):
                    ts=targets(r["text"].split())
                    events,err=check_words(x,r,decoder,aligner) if positive else ([],None)
                    record=dict(id=r["id"],sha256=r["sha256"],events=events,error=err,
                                count=len(ts),agrees=z["asr"]==ts,asr=z["asr"],related=z["related"])
                    fp.write(json.dumps(dict(signature=sig,row=record),allow_nan=False)+"\n")
                    seen[r["id"]]=record
                fp.flush()
                if len(seen)%128<len(batch):
                    print(index,len(seen),"/",len(rows),"speech labels")
                time.sleep(rest)
    result=[seen[r["id"]] for r in rows]
    assert len(result)==len(seen)
    print(index,"matched words",sum(len(r["events"]) for r in result), "of",sum(r["count"] for r in result),
          "agreement",Counter((bool(r["count"]),r["agrees"]) for r in result))
    write(p,dict(signature=sig,rows=result))


def main(parts,rest):
    import mlx.core as mx
    from mlx_audio.stt import load_model

    mx.set_cache_limit(220*2**20)
    decoder=subprocess.Popen([".trainenv/bin/python","-B","-u","-m","detection.student.phones"],
                             stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    asr=load_model(str((ASSETS/MODELS["asr"]).resolve()))
    asr.set_dtype(mx.float16)
    mx.eval(asr.parameters())
    enable_equal_length_batches(asr)
    aligner=load_model(str((ASSETS/MODELS["aligner"]).resolve()))
    for index in parts:
        file=INDEX if index==0 else OUT/f"part-{index}.json"
        p=file.parent/f"annotations-{index}.json"
        sig=dict(file=digest(file),program=digest(Path(__file__)))
        if p.is_file():
            assert read(p)["signature"]==sig
            continue
        if index==0:
            annotations(p,sig,decoder,aligner,asr,rest)
        else:
            podcast(index,p,sig,decoder,aligner,asr,rest)
    decoder.stdin.close()
    assert decoder.wait(timeout=15)==0


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("parts",nargs="+",type=int,choices=[0,1,3,6])
    parser.add_argument("--rest",type=float,default=0.03)
    main(**vars(parser.parse_args()))
