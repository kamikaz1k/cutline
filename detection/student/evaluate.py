"""Dev-only threshold sweep. The held-out path accepts only locked combinations."""

import argparse
from pathlib import Path

import numpy as np

from ..cadence.calibrate import ALPHA, ORDER, PENALTY, serial_check
from ..cadence.policy import CAPS as PREVIOUS
from ..cadence.policy import cutoffs, fire, predict
from ..cadence.score import Playback
from ..nemotune.calibration import rank
from ..nemotune.policy import MODES, combine, views
from ..recovery.decision import reduce_scores, smooth
from ..recovery.evaluate import differences, intervals
from ..recovery.grading import adaptive
from .predict import ARMS, LOCK, TAGS, files, path, scores
from .shared import BUDGETS, C20, LIMITS, ROOT, digest, publish, read, write

TIERS = ("primary","strict")
CAPS = {ms: {tier:PREVIOUS[ms][tier] for tier in TIERS} for ms in BUDGETS}
CAL = ROOT / "calibration"
RESULTS = ROOT / "results"
PROTOCOL = Path("docs/EARLYBIRD_DISTILL_PROTOCOL.md")


def pin():
    codes = [
        "student/evaluate", "student/predict", "student/model", "student/fit", "student/front",
        "cadence/score", "cadence/policy", "cadence/calibrate", "bird_batch", "bird_encoder",
        "nemotune/calibration", "nemotune/policy", "nemotune/precision", "recovery/decision",
        "recovery/grading", "bird_end", "bird_data", "score",
    ]
    checks = [Path("detection")/(k+".py") for k in codes]
    return {str(k):digest(k) for k in checks+[PROTOCOL,ROOT/"run.json",ROOT/"training.json"]}


def sweep(name, d, progress):
    assert d.split == "dev" and d.hop == 20
    assert len(d.rows) == 9196 and sum(map(len, d.words.values())) == 764
    marks = views(d.m)
    controls = [np.flatnonzero(d.kind[d.owners] == i) for i in (0, 1)]
    limits = [{v[i] for m in CAPS.values() for v in m.values()} for i in (0, 1)]
    ends = {ms: (240, adaptive(ms)["extension"]) for ms in BUDGETS}
    rows = []
    for mode in ORDER:
        raw = combine(d.m, marks, mode)
        for alpha in ALPHA:
            mat = smooth(raw, d.off, alpha)
            for p in PENALTY:
                v = mat.copy()
                v[:, 1] -= p
                scores, labels = reduce_scores(v)
                ordinary, similar = (
                    cutoffs(scores, labels, d, controls[j], limits[j]) for j in (0, 1)
                )
                memo = {}
                for ms in BUDGETS:
                    if mode not in MODES[ms]:
                        continue
                    for tier, (a, b) in CAPS[ms].items():
                        th = max(ordinary[a], similar[b])
                        if th not in memo:
                            memo[th] = fire(scores, labels, d, th)
                        for ext in ends[ms]:
                            stats = d.playback(memo[th], ms, ext, waits=8.0, grid=10)["stats"]
                            assert stats["ordinary"] <= a and stats["confusable"] <= b
                            rows.append(
                                {
                                    "name": name,
                                    "hop": d.hop,
                                    "ms": ms,
                                    "mode": mode,
                                    "smooth": alpha,
                                    "penalty": p,
                                    "tier": tier,
                                    "threshold": th,
                                    "extension": ext,
                                    "dev": stats,
                                }
                            )
        progress(mode, len(rows))
    return rows


def select():
    if LOCK.is_file():
        return locked()
    CAL.mkdir(exist_ok=True)
    seal = pin()
    all_rows = []
    for i,tag in enumerate(TAGS):
        file = CAL/(tag+".json")
        sig = dict(code=seal,dev=digest(path("dev",tag).with_suffix(".json")))
        if not file.exists():
            d = Playback("dev",scores("dev",tag),20)
            def progress(mode,n,i=i,tag=tag):
                print(tag,mode,n,"dev configurations")
                publish(checks=len(TAGS)*len(ORDER),checked=i*len(ORDER)+ORDER.index(mode)+1)
            rows = sweep(tag,d,progress)
            for ms in BUDGETS:
                for tier in TIERS:
                    best=max((c for c in rows if c["ms"]==ms and c["tier"]==tier),key=rank)
                    alerts=predict(d,best)
                    serial_check(d,best,alerts)
                    stats=d.playback(alerts,ms,best["extension"],8.0,grid=10)["stats"]
                    assert stats == best["dev"]
            write(file,dict(signature=sig,rows=rows))
        data=read(file)
        assert data["signature"]==sig
        all_rows.extend(data["rows"])
    selected=[]
    primary={}
    for ms in BUDGETS:
        for tier in TIERS:
            options=[v for v in all_rows if v["ms"]==ms and v["tier"]==tier]
            for arm in ARMS:
                cfg=max((v for v in options if v["name"].split("-")[0]==arm),key=rank)
                selected.append(cfg)
                print(ms,tier,cfg["name"],*(cfg["dev"][k] for k in ("accepted","ordinary","confusable","open")))
            if tier=="primary":
                primary[str(ms)]=max(options,key=rank)
    assert len(selected)==len(ARMS)*len(BUDGETS)*len(TIERS)
    out=dict(code=seal,settings=selected,primary=primary,
             calibration={tag:digest(CAL/(tag+".json")) for tag in TAGS},
             files={tag:[digest(f) for f in files(tag)] for tag in TAGS})
    write(LOCK,out)
    LOCK.with_suffix(".sha256").write_text(digest(LOCK)+"\n")
    publish(validating=1,comparisons=len(selected),compared=0)
    return out


def locked():
    assert digest(LOCK)==LOCK.with_suffix(".sha256").read_text().strip()
    doc=read(LOCK)
    assert doc["code"]==pin()
    assert doc["calibration"]=={tag:digest(CAL/(tag+".json")) for tag in TAGS}
    assert doc["files"]=={tag:[digest(f) for f in files(tag)] for tag in TAGS}
    return doc


def incumbent(ms):
    if ms == 500:
        from ..nemotune.precision import check_grids
        from ..recovery.evaluate import details
        from ..recovery.grading import Corpus
        d=Corpus("test")
        ref=check_grids(d,details("nemotron",ms),ms,240,d.nemo_times)
    else:
        ref=read(C20/"results"/f"grid10-{ms}-fast-primary.json")
    assert tuple(ref["stats"][k] for k in ("accepted","ordinary","confusable"))==LIMITS[ms]
    return ref


def test():
    doc=locked()
    RESULTS.mkdir(exist_ok=True)
    refs={ms:incumbent(ms) for ms in BUDGETS}
    rows=[]
    for tag in sorted({v["name"] for v in doc["settings"]}):
        d=Playback("test",scores("test",tag),20)
        for cfg in doc["settings"]:
            if cfg["name"]!=tag:
                continue
            ms, tier=cfg["ms"],cfg["tier"]
            events=predict(d,cfg)
            serial_check(d,cfg,events)
            actual=d.playback(events,ms,cfg["extension"],8.0,grid=10,details=True)
            result=actual["stats"]
            assert result["n"]==938 and len(d.rows)==10610
            focus=cfg==doc["primary"][str(ms)]
            gain=differences(refs[ms],actual)
            result_file=RESULTS/f"{tag}-{ms}-{tier}.json"
            write(result_file,actual)
            target,ordinary,similar=LIMITS[ms]
            cap=result["ordinary"]<=ordinary and result["confusable"]<=similar
            sensitivity={}
            if focus:
                for cost in (12.0,20.0):
                    sensitivity[str(int(cost))]=d.playback(events,ms,cfg["extension"],cost,grid=10)["stats"]
            rows.append(dict(tag=tag,ms=ms,tier=tier,focus=focus,within=cap,stats=result,
                             retain=cap and result["accepted"]*100>=target*95,
                             change=gain,intervals=intervals(d,refs[ms],actual,"speaker") if focus else {},
                             sensitivity=sensitivity,file=result_file.name,sha256=digest(result_file)))
            publish(compared=len(rows))
            print(tag,ms,tier,*(result[k] for k in ("accepted","ordinary","confusable","open")),cap,focus)
    assert len(rows)==len(doc["settings"]) and sum(row["focus"] for row in rows)==3
    write(RESULTS/"summary.json",dict(selection=digest(LOCK),results=rows,hours=d.hours))
    publish(benchmark=1)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("split",choices=["dev","test"])
    args=p.parse_args()
    select() if args.split=="dev" else test()
