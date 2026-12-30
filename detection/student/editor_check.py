"""Audit the app's two edit policies on identical, already saved detector alerts."""

from collections import Counter

from ..bird_data import phones
from ..bird_end import active_trace
from ..cadence.predict import predictions
from ..recovery.evaluate import details
from ..recovery.observations import clocks, inputs
from .fresh_score import FRESH, GRADES, grade
from .shared import BUDGETS, C20, ROOT, digest, read, write


def validate_player():
    p=FRESH/"player-masks.json"
    masks=read(p)
    verified=0
    for engine in ("staged","rapid"):
        for ms in BUDGETS:
            key=f"{engine}-{ms}"
            expected=read(GRADES/f"{engine}-held-{ms}-app.json")["clips"]
            assert len(masks[key])==len(expected)==19
            for r in expected:
                stop=r["samples"]/16
                clipped=[[a,min(b,stop)] for a,b in masks[key][r["id"]] if a<stop]
                assert r["cuts"]==clipped,(key,r["id"],r["cuts"],clipped)
                verified+=1
    return {"verified":verified,"masks":digest(p)}


def main():
    rows=inputs("test")
    marks=phones("test",rows)
    lens,off=clocks(rows)
    z=predictions("test","step8")
    result={}
    for ms in BUDGETS:
        for engine in ("staged","rapid"):
            prior=details("nemotron",ms) if engine=="staged" else read(C20/f"results/grid10-{ms}-fast-primary.json")
            hits={r["clip"]:r["signals"] for r in prior["clips"]}
            recs={k:[] for k in ("common","app","slow")}
            for i,row in enumerate(rows):
                ts=row["times"]
                if not ts and row["kind"]=="target":
                    # This recording has no reliable timestamp. It is outside the 938-word metric.
                    continue
                truth=[dict(word=w,label=c,times=[a,b],first=p,agrees=True)
                       for w,c,(a,b),p in zip(row["words"],row["labels"],ts,marks.get(row["id"],[]),strict=True)]
                signals=hits.get(i,[])
                trails=active_trace(signals,z[4*off[i]:4*(off[i]+lens[i])],hop=20) if engine=="rapid" else {}
                key="staged" if engine=="staged" else str(ms)
                events=[dict(label=c,time=t,active=[v for _,v,_ in trails.get(t,[])]) for c,t in signals]
                payload=dict(shift=0,samples=row["samples"],events={key:events},activeSeconds=0,packets=0)
                item=dict(id=row["id"],kind=row["kind"],group=row["speaker"],samples=row["samples"],
                          raw_count=len(ts),events=truth,agrees=True)
                for mode in recs:
                    if not truth and not signals:
                        continue
                    rec=grade(item,payload,engine,ms,mode)
                    recs[mode].append((i,rec))
            output={}
            for mode,records in recs.items():
                counts=Counter()
                words=[]
                for i,record in records:
                    kind=rows[i]["kind"]
                    if kind in ("ordinary","confusable"):
                        counts[kind]+=record["alerts"]
                        counts[kind+"MS"]+=record["removed"]
                    else:
                        counts["unmatched"]+=len(record["extra"])
                        counts["extraMS"]+=record["outside"]
                    for w in record["words"]:
                        w["clip"]=i
                        words.append(w)
                        for k in ("accepted","full","matched","open","pastMS"):
                            counts[k]+=w[k]
                assert len(words)==938
                for w,old in zip(words,prior["words"],strict=True):
                    assert all(w[k]==old[k] for k in ("clip","index","a","b","p","word"))
                counts["rawOrdinary"]=prior["stats"]["ordinary"]
                counts["rawConfusable"]=prior["stats"]["confusable"]
                counts["n"]=len(words)
                output[mode]=dict(counts)
                print(ms,engine,mode,*(counts[k] for k in ("accepted","full","open","ordinary","confusable")))
                write(ROOT/f"editor-{engine}-{ms}-{mode}.json",words)
            result[f"{engine}-{ms}"]=output
    write(ROOT/"editor.json",result)


if __name__=="__main__":
    main()
    if (FRESH/"player-masks.json").exists():
        print(validate_player())
