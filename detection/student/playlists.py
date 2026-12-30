"""Make label-free native manifests. Hash every input. No detector reads the answer key."""

import argparse
from pathlib import Path

from .conversations import INDEX
from .podcasts import selected
from .shared import ROOT, digest, read, write

FRESH = ROOT / "fresh"
REFERENCES = FRESH / "native"
TAGS = ("held","other","ordinary","confusable","long")


def rows(tag):
    if tag == "long":
        return read(INDEX)["rows"]
    if tag == "other":
        data,_=selected((1,3,6))
        return [r for r in data if r["kind"]=="target" and not r["group"]]
    data,_=selected((1,3))
    if tag=="held":
        return [r for r in data if r["kind"]=="target" and r["group"]]
    assert tag in ("ordinary","confusable")
    return [r for r in data if r["kind"]==tag]


def records(tag):
    phases=(0,20,40,60) if tag in ("held","other") else (0,)
    data=rows(tag)
    return [dict(id=r["id"],path=r["path"],samples=r["samples"],sha256=r["sha256"],shift=shift)
            for shift in phases for r in data]


def prepare(tag):
    out=FRESH/(tag+".json")
    table=records(tag)
    if out.exists():
        assert read(out)==table
    else:
        write(out,table)
    print(tag,len(table),"inputs",round(sum(r["samples"] for r in table)/57600000,4),"hours",digest(out))
    return out


def check():
    paired=Path("artifacts/podcasts/paired")
    base=read(REFERENCES/"staged/mix-0.json")
    rapid=read(REFERENCES/"rapid/mix-0.json")
    std=read(paired/"native-rapid.json")
    assert rapid["sha256"]==base["sha256"]==std["sha"]
    assert [[e["label"],e["time"]] for e in base["events"]["staged"]]==[
        [e["label"],e["heard"]] for e in read(paired/"mix-nemotron.json")["alerts"]]
    for ms in ("100","250","500"):
        assert [[e["label"],e["time"]] for e in rapid["events"][ms]]==std["alerts"][ms]
    files=sorted(Path("podcasts/App").glob("Nemo*.swift"))
    files += [Path("podcasts/Tests/StudentReference.swift"), Path("podcasts/App/PairedPCM.swift")]
    for name in ("NemoStream","NemoRapid"):
        header=paired/(name+".json")
        assert digest(paired/(name+".bin"))==read(header)["sha256"]
        files.append(header)
    report=dict(program={str(p):digest(p) for p in files},
                binary=digest(ROOT/"StudentReference"),
                staged=len(base["events"]["staged"]),rapid=sum(map(len,rapid["events"].values())))
    rec=FRESH/"parity.json"
    if rec.exists():
        assert report==read(rec)
    else:
        write(rec,report)
    print("App reference parity",report["staged"],report["rapid"])


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("tags",nargs="+",choices=TAGS)
    p.add_argument("--qa",action="store_true")
    args=p.parse_args()
    if args.qa:
        check()
    for tag in args.tags:
        prepare(tag)
