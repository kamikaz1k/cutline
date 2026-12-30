"""Pair fresh reference intervals and irrevocable alerts after all inference is over."""

import argparse
from pathlib import Path

import numpy as np

from ..bird_end import endpoint, exposure, merged
from ..nemotune.precision import start_ms
from ..recovery.grading import adaptive
from ..score import pair
from .conversations import INDEX
from .playlists import FRESH, REFERENCES, TAGS, rows
from .podcasts import OUT
from .shared import BUDGETS, digest, read, write

PAIRED = Path("artifacts/podcasts/paired")
EXT = {r["ms"]:r["extension"] for r in read(PAIRED/"NemoRapid.json")["rules"]}
GRADES = FRESH / "grades"
MODES = ("common","app","slow")
MODELS = ("staged","rapid","acoustic","direct","student")


def labels(tag):
    data = rows(tag)
    if tag == "long":
        doc = read(INDEX.parent/"annotations-0.json")
        assert doc["signature"]["file"]==digest(INDEX)
        aux = {(r["id"],r["index"]):r for r in doc["rows"]}
        for row in data:
            row["group"] = "+".join(row["speakers"])
            for i,e in enumerate(row["events"]):
                other = aux[(row["id"],i)]
                assert other["original"]==e["times"]
                e.update(agrees=other["agrees"],forced=other["forced"])
            row["raw_count"]=len(row["events"])
            row["agrees"] = True
        return data
    by_id={}
    for index in (1,3,6):
        if not (OUT/f"annotations-{index}.json").exists():
            continue
        doc=read(OUT/f"annotations-{index}.json")
        assert doc["signature"]["file"]==digest(OUT/f"part-{index}.json")
        by_id.update((row["id"],row) for row in doc["rows"])
    for r in data:
        z=by_id[r["id"]]
        assert z["sha256"]==r["sha256"]
        r["group"] = r["group"] or r["doc"]
        r["events"] = [dict(e,agrees=z["agrees"]) for e in z["events"]]
        r["raw_count"] = z["count"]
        r["agrees"]=z["agrees"]
    return data


def trace(r, method, shift):
    engine="staged" if method=="acoustic" else method
    path=REFERENCES/engine/f"{r['id']}-{shift}.json"
    t=read(path)
    assert t["id"]==r["id"] and t["engine"]==engine and t["sha256"]==r["sha256"]
    assert t["shift"]==shift and t["samples"]==r["samples"]+16*shift
    return t


def span(event, ms, extension, mode, staged, stop, step):
    """Use a common editor for the benchmark. Also show the two shipped app editors."""
    assert mode in MODES
    wait={"common":8.0,"app":0.0,"slow":16.0}[mode]
    t=event["time"]
    if mode=="app":
        # As in EpisodeFilter.swift, a precomputed podcast mask has no processing backlog.
        safety=0 if staged else 20
        left=max(0,t+safety-ms)
        end=t+240
        if not isinstance(extension,int):
            for j,value in enumerate(event["active"],1):
                now=t+j*step
                if now>t+400 or now+safety-ms>end:
                    break
                if value>=extension["threshold"]:
                    end=max(end,now+extension["padding"])
    else:
        left=start_ms(t,wait,ms,10)
        future=[[t+j*step,v,None] for j,v in enumerate(event["active"],1)]
        end=endpoint(t,ms,wait,future,extension)
    return left,min(stop,end)


def grade(row, output, method, ms, mode, alt=False):
    shift=output["shift"]
    stop=output["samples"]/16
    staged=method in ("staged","acoustic")
    step=80 if staged or method=="direct" else 20
    key=method if staged else str(ms)
    if staged:
        ext=240
    elif method=="direct":
        ext=adaptive(ms)["extension"]
    elif method=="rapid":
        ext=EXT[ms]
    else:
        ext=output["extensions"][key]
    alerts=output["events"][key]
    signals=[]
    spans={}
    last=0
    for alert in alerts:
        c,t=alert["label"],alert["time"]
        assert 1<=c<=5 and t>=last and (t-20)%step==0
        last=t
        left,right=span(alert,ms,ext,mode,staged,stop,step)
        # Count before merging but only if this decision could cut real, non-padding audio.
        if left>=right or right<=shift:
            continue
        signals.append([c,t])
        spans[(c,t)]=(max(left,shift),right)
    assert len(spans)==len(signals)
    cuts=merged(spans.values())
    targets=row["events"]
    bounds=[(e.get("forced") or e) if alt else e for e in targets]
    times=[(a+shift,b+shift) for a,b in (e["times"] for e in bounds)]
    ids=[e["label"] for e in targets]
    paired=pair(dict(labels=ids,times=times),signals)
    words=[]
    for i,(a,b) in enumerate(times):
        assert 0<=a<b<=stop+1
        first=(bounds[i]["first"]+shift) if bounds[i]["first"] is not None else a
        c=ids[i]
        fired=paired.get(i)
        left,right=spans.get((c,fired),(0,0))
        hearing=exposure(a,b,first,cuts)
        words.append(dict(id=row["id"],index=i,word=targets[i]["word"],a=a,b=b,p=first,
                          matched=int(fired is not None),t=fired,full=int(left<=a and b<=right),
                          accepted=int(left<=first and b<=right),open=hearing["playOpen"],
                          audibleMS=hearing["playAudibleMS"],pastMS=hearing["playBeyondMS"],
                          agrees=targets[i]["agrees"]))
    matched={(ids[i],v) for i,v in paired.items()}
    extra=[(c,t) for c,t in signals if (c,t) not in matched]
    overlap=sum(max(0,min(b,v)-max(a,u)) for a,b in cuts for u,v in merged(times))
    removed=sum(b-a for a,b in cuts)
    return dict(id=row["id"],group=row["group"],shift=shift,samples=row["samples"],words=words,
                annotated=row["raw_count"],alerts=len(signals),agrees=row["agrees"],extra=extra,
                removed=removed,outside=removed-overlap,cuts=cuts,seconds=output["activeSeconds"],
                late=output.get("latePackets"),packets=output["packets"])


def stats(records):
    flat=[word for r in records for word in r["words"]]
    hrs=sum(r["samples"] for r in records)/57600000
    active=sum(r["seconds"] for r in records)
    extra=sum(len(r["extra"]) for r in records)
    n_agree = sum(w["agrees"] for w in flat)
    agreed= [r for r in records if r["agrees"]]
    agreed_hours=sum(r["samples"] for r in agreed)/57600000
    other = sum(len(r["extra"]) for r in agreed)
    return dict(n=len(flat),groups=len(set(r["group"] for r in records)),recordings=len(records),
                hours=hrs,annotated=sum(r["annotated"] for r in records),
                **{k:sum(r[k] for r in flat) for k in ("accepted","open","matched","full","audibleMS","pastMS")},
                agreed=n_agree,agreed_hits=sum(r["accepted"] for r in flat if r["agrees"]),
                extra=extra,extraPH=extra/hrs,agreedHours=agreed_hours,agreedExtra=other,
                agreedExtraPH=other/agreed_hours if agreed_hours else None,
                alerts=sum(r["alerts"] for r in records),edits=sum(len(r["cuts"]) for r in records),
                outsideMS=sum(r["outside"] for r in records),seconds=active,
                outsideSecH=sum(r["outside"] for r in records)/(1000*hrs),
                speed=hrs*3600/active if active else None,
                late=sum(r["late"] or 0 for r in records),packets=sum(r["packets"] for r in records))


def stability(grades):
    keys=[[(w["id"],w["index"]) for r in g for w in r["words"]] for g in grades]
    assert all(k==keys[0] for k in keys)
    hits=np.array([[w["accepted"] for r in g for w in r["words"]] for g in grades])
    count=hits.sum(axis=0)
    return dict(always=int((count==len(grades)).sum()),sometimes=int(((count>0)&(count<len(grades))).sum()),
                never=int((count==0).sum()),offsets=hits.sum(axis=1).tolist())


def evaluate(tag,method,ms):
    data=labels(tag)
    phases=(0,20,40,60) if tag in ("held","other") else (0,)
    pairs=[[(r,trace(r,method,s)) for r in data] for s in phases]
    result={}
    for mode in MODES:
        recs=[[grade(r,t,method,ms,mode) for r,t in examples] for examples in pairs]
        key=f"{method}-{tag}-{ms}-{mode}"
        record=dict(stats=stats(recs[0]),clips=recs[0])
        if len(phases)>1:
            record["stability"]=stability(recs)
            record["offsets"]=[stats(g) for g in recs]
        if tag=="long":
            record["realigned"]=stats([grade(r,t,method,ms,mode,True) for r,t in pairs[0]])
        p=GRADES/(key+".json")
        write(p,record)
        result[mode]=dict(file=p.name,sha=digest(p),**{k:v for k,v in record.items() if k!="clips"})
    return result


def main(tags,methods):
    GRADES.mkdir(exist_ok=True)
    for tag in tags:
        for method in methods:
            if method=="student":
                from .evaluate import locked
                locked()
            out={}
            for ms in ((500,) if method=="direct" else BUDGETS):
                result=evaluate(tag,method,ms)
                out[str(ms)] = result
                r=result["common"]
                s=r["stats"]
                print(tag,method,ms,*(s[k] for k in ("accepted","n","full","open","extra","hours")),
                      r.get("stability",{}).get("offsets"),"app",result["app"]["stats"]["accepted"])
            write(GRADES/f"{method}-{tag}.json",out)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tags",nargs="+",choices=TAGS)
    p.add_argument("--methods",nargs="+",choices=MODELS,default=["staged","acoustic","rapid"])
    main(**vars(p.parse_args()))
