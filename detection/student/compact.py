"""Replay the frozen compact contenders on the same PCM as the native test.

Use exact causal masks, with a left overlap longer than the network history.
The decision gate and the extension rule always see the whole score stream.
Batched throughput here is not a device speed measurement.
"""

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..bird_end import active_trace
from ..cadence.realtime import batch_events
from ..earlybird_corpus import pcm
from ..recovery.calibrate import locked as direct_lock
from ..recovery.common import OUT as DIRECT, PRIMARY
from ..recovery.decision import apply
from ..recovery.grading import adaptive
from ..recovery.native import Stream
from ..recovery.predict import weights as direct_weights
from ..tokens import steps
from .playlists import FRESH, REFERENCES, TAGS
from .predict import files, load_encoder, logits
from .shared import digest, publish, read, write


class Detector:
    def __init__(self, name):
        import mlx.core as mx
        from ..bird_live import load_head
        from .front import weights

        mx.set_cache_limit(192*2**20)
        self.name=name
        self.direct=name=="direct"
        if self.direct:
            config=read(PRIMARY)
            self.cfg=next(c for c in direct_lock()["settings"]
                          if c["kind"]=="direct" and c["ms"]==500 and c["tier"]=="matched")
            assert config["hop"]==80 and self.cfg["net"]=="direct-06"
            head=PRIMARY.parent/config["head"]
            assert digest(head)==config["sha256"]
            self.verifier=Stream.load(direct_weights(self.cfg["net"]))
            self.enc=weights()
            self.head=load_head(head)
            self.hop=80
            self.overlap=80
            self.rules={500:self.cfg|{"extension":adaptive(500)["extension"]}}
            self.pin=[digest(head),config["encoder_sha256"],digest(direct_weights(self.cfg["net"]))]
        else:
            from .evaluate import locked
            self.rules={int(k):v for k,v in locked()["primary"].items() if v["name"]==name}
            assert self.rules
            self.enc=load_encoder(name)
            self.head=load_head(files(name)[1])
            self.hop=20
            self.overlap=224
            self.pin=[digest(p) for p in files(name)]

    def forward(self,raw):
        import mlx.core as mx
        from ..bird_encoder import encode,quantize

        z=encode(self.enc,mx.array(raw[None]))[0]
        q=quantize(z).reshape(1,len(raw),1920)
        m=logits(self.head,q.astype(mx.float32))
        mx.eval(q,m)
        return np.asarray(q)[0],np.asarray(m)[0]

    def read(self,raw,rest,chunk=1280):
        # Each layer has a 16-position attention window. Six layers, the
        # convolutional history and the full 62-tick causal head fit in this halo.
        primary,second=[],[]
        if self.direct:
            self.verifier.reset()
        elapsed=0.0
        for j in range(0,len(raw),chunk):
            lo=max(0,j-self.overlap)
            start=time.perf_counter()
            q,m=self.forward(raw[lo:j+chunk])
            m=m[j-lo:]
            q=q[j-lo:]
            assert np.isfinite(m).all()
            primary.append(m)
            if self.direct:
                second.append(self.verifier.push(m,q)[0])
            elapsed+=time.perf_counter()-start
            if rest:
                time.sleep(rest)
        return np.concatenate(primary), (np.concatenate(second) if self.direct else None), elapsed

    def decisions(self,m,z):
        if self.direct:
            ctx=SimpleNamespace(m=m,off=np.zeros(1,np.int64),owners=np.zeros(len(m),np.int32))
            return {500:apply(ctx,z,self.cfg).get(0,[])}
        return {ms:batch_events(m,r) for ms,r in self.rules.items()}

    def qa(self,rest):
        from ..bird_live import blocks
        row=read(FRESH/"mix.json")[0]
        x=pcm(row)
        n=(len(x)+48000-320+1279)//1280+1
        raw=blocks(x,n*(80//self.hop),self.hop)
        m,z,_=self.read(raw,rest,chunk=224)
        a,b,_=self.read(raw,rest,chunk=1024)
        assert self.decisions(m,z)==self.decisions(a,b)
        prefix=115
        changed=raw[:256].copy()
        changed[prefix:]=np.random.default_rng(1782).normal(size=changed[prefix:].shape)
        _,orig=self.forward(raw[:256])
        _,alt=self.forward(changed)
        np.testing.assert_array_equal(alt[:prefix],orig[:prefix])
        assert float(np.abs(orig[prefix:]-alt[prefix:]).max())>1e-3
        record=dict(prefix=prefix,overlap=self.overlap,cosine=float(np.mean(
              (m*a).sum(-1)/np.maximum(np.linalg.norm(a,axis=-1)*np.linalg.norm(m,axis=-1),1e-8))),
                    program=digest(Path(__file__)),weights=self.pin)
        if self.direct:
            path=DIRECT/"continuous/mix.npz"
            assert digest(path)==read(path.with_suffix(".json"))["sha"]
            with np.load(path,allow_pickle=False) as f:
                self.verifier.reset()
                ref=self.decisions(f["m"],self.verifier.push(f["m"],f["x"])[0])
                got=self.decisions(m,z)
                assert got==ref,(got,ref)
                record["maxMargin"]=float(abs(m-f["m"]).max())
                record["nativeHeadEvents"]=len(ref[500])
        print(self.name,record)
        assert record["cosine"]>0.9999
        write(FRESH/(self.name+"-qa.json"),record)

    def replay(self,row,rest):
        from ..bird_live import blocks
        raw=pcm(row)
        if row["shift"]:
            raw=np.pad(raw,(16*row["shift"],0))
        n=steps(len(raw))*(80//self.hop)
        data=blocks(raw,n,self.hop)
        m,z,active=self.read(data,rest)
        events={}
        for ms,signals in self.decisions(m,z).items():
            tail=active_trace(signals,m,hop=self.hop)
            events[str(ms)]=[dict(label=c,time=t,active=[v for _,v,_ in tail[t]]) for c,t in signals]
        return dict(id=row["id"],shift=row["shift"],samples=len(raw),sha256=row["sha256"],
                    weights={str(ms):self.pin for ms in self.rules},activeSeconds=active,
                    packets=n,events=events,extensions={str(ms):r["extension"] for ms,r in self.rules.items()})


def main(method,tags,rest):
    import mlx.core as mx
    if method=="student":
        from .evaluate import locked
        names=sorted({r["name"] for r in locked()["primary"].values()})
    else:
        names=["direct"]
    out=REFERENCES/method
    out.mkdir(parents=True,exist_ok=True)
    totals=sum(len(read(FRESH/(t+".json"))) for t in tags)
    for index,name in enumerate(names):
        model=Detector(name)
        model.qa(rest)
        start=time.monotonic()
        count=0
        for tag in tags:
            playlist=read(FRESH/(tag+".json"))
            for i,r in enumerate(playlist):
                p=out/f"{r['id']}-{r['shift']}.json"
                prev=read(p) if p.exists() else {}
                key=str(next(iter(model.rules)))
                if prev:
                    assert prev["sha256"]==r["sha256"] and prev["engine"]==method
                    assert prev["program"]==digest(Path(__file__))
                if key in prev.get("events",{}):
                    assert prev["weights"][key]==model.pin
                else:
                    current=model.replay(r,rest)
                    for k in ("events","extensions","weights"):
                        assert not set(prev.get(k,{})).intersection(current[k])
                        current[k].update(prev.get(k,{}))
                    write(p,dict(current,engine=method,program=digest(Path(__file__))))
                count+=1
                if i%100==0 or i+1==len(playlist) or tag=="long":
                    print(tag,name,i+1,"/",len(playlist),round(time.monotonic()-start,1))
                    publish(compact_done=index*totals+count,compact_total=len(names)*totals,
                            compact_method=int(method=="student")+1)
        del model
        mx.clear_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("method",choices=["direct","student"])
    parser.add_argument("tags",nargs="*",choices=TAGS)
    parser.add_argument("--rest",type=float,default=0.05)
    main(**vars(parser.parse_args()))
