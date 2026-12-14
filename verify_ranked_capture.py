"""Check selected addresses, peak positions and bytes against a full forward on the same input."""
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import numpy as np


def verify_edited_peaks(folder):
    from types import SimpleNamespace
    import torch
    from sandbox.connections import ConnectionPlan
    from sandbox.contracts import Experiment
    from sandbox.engine import positions
    from sandbox.ranked_capture import RankedArrays,RankedCapture

    projection=torch.nn.Linear(3,2,bias=False)
    with torch.no_grad():
        projection.weight.copy_(torch.tensor([[3.,1.,1.],[4.,0.,0.]]))
    meta=dict(family="test-dense",width=3,layers=2,snapshot="fixture",stage="post",adapter="fixture")
    runtime=SimpleNamespace(meta=meta,projection=lambda layer:projection,gpt=False)
    spec=Experiment(prompt="x",capture={"profile":"minimal","precision":"fp32","top_channels":3},
                    connections=[dict(kind="projection",source="L0N0",destination=f"L0R{dim}",value=0,position=1) for dim in (0,1)],
                    rules=[dict(address="L1N2",op="zero")])
    buf=RankedCapture(spec,runtime,[0,1],{0,1},2,ConnectionPlan(runtime,spec),lambda rule:positions(rule,2,2))
    # Reverse visit order so tied scores test address and position tie breaking.
    for layer in (1,0):
        before=torch.tensor([[2.,10.,10.],[2.,10.,10.]])
        after=before.clone()
        if layer==1:after[0,2]=0.
        buf.observe(layer,[1,0],before,after)
    path=Path(folder)/"peaks.npz"
    info=buf.finish(path,2)
    store=RankedArrays(path)
    assert [(v["address"],v["position"]) for v in info["ranking"]]==[("L0N0",0),("L0N1",0),("L1N2",0)]
    assert store.score(0,1,0)==0 and store["post/0"][1,0]==2
    assert store["pre/1"][1,2]==10 and store["post/1"][1,2]==0
    assert info["required_channels"]==2 and info["observations"]==5


def verify(key):
    from fastapi.testclient import TestClient
    from sandbox.contracts import Experiment
    from sandbox.engine import arrays,execute,record,run_dir
    from sandbox.models import Runtime,canonical
    from sandbox.service import app
    r=Runtime(key);meta=r.meta
    def run(profile,**overrides):
        spec=Experiment(model=key,prompt="Hello.",backend="native",steps=2 if key=="tiny" else 0,
                        capture={"profile":profile,"precision":"fp32" if profile=="full" else "int8",**overrides})
        job=uuid4().hex;execute(job,spec,r,lambda _:None)
        return record(job),arrays(job)
    ref,full=run("full")
    limit=8 if key=="qwen35-4B" else 4
    light,g=run("compact");mini,mg=run("minimal",**({} if limit==8 else {"top_channels":limit}))
    assert ref["ids"]==light["ids"]==mini["ids"]
    all_peaks=[];checks=0
    for i in ref["layers"]:
        if meta.get("expert_width"):
            w=r.blocks[i].block_sparse_moe.experts.down_proj.detach()
            norms=np.concatenate([np.linalg.norm(x.float().cpu().numpy(),axis=0) for x in w])
        else:
            w=r.projection(i).weight.detach()
            norms=np.linalg.norm(w.float().cpu().numpy(),axis=1 if r.gpt else 0)
        a=full[f"post/{i}"][:];score=np.abs(a)*norms
        if meta.get("expert_width"):
            routes=full[f"route_ids/{i}"][:];weights=full[f"route_weights/{i}"][:]
            scales=np.zeros((len(a),meta["experts"]),np.float32)
            np.put_along_axis(scales,routes,weights,axis=1)
            score*=np.repeat(scales,meta["expert_width"],axis=1)
        score=np.where(np.isfinite(score)&(score>0),score,-np.inf)
        for pos,row in enumerate(score):
            n=light["capture_format"]["top_channels"];order=np.argsort(-row,kind="stable")[:n]
            expected=order[np.isfinite(row[order])]
            got=g.channels_at(i,pos)
            assert len(got)==len(expected)
            np.testing.assert_allclose(np.sort(row[got]),np.sort(row[expected]),rtol=1e-5,atol=1e-10)
            for ch in got[:3]:np.testing.assert_allclose(g.score(i,pos,ch),row[ch],rtol=1e-5)
            checks+=1
        for n in np.argsort(-score.max(axis=0),kind="stable")[:limit]:
            pos=int(np.argmax(score[:,n]))
            if np.isfinite(score[pos,n]):all_peaks.append((float(score[pos,n]),i,int(n),pos))
    all_peaks.sort(key=lambda item:(-item[0],item[1],item[2],item[3]))
    ranks=mini["capture_format"]["ranking"]
    assert [(v["layer"],v["channel"],v["position"]) for v in ranks]==[v[1:] for v in all_peaks[:limit]]
    assert sum(len(mg.channels_at(i,p)) for i in ref["layers"] for p in range(len(ref["ids"])))==len(ranks)==limit
    with TestClient(app) as c:
        sample=ranks[0];p=sample["position"];n=sample["channel"];i=sample["layer"]
        def get(run,path,**params):
            res=c.get(f"/api/runs/{run}/{path}",params=params);res.raise_for_status();return res
        unit=get(mini["run"],"neuron",address=sample["address"],position=p).json()
        assert unit["execution"]=="executed" and abs(unit["after"]-full[f"post/{i}"][p,n])<=unit["storage_error_bound"]
        other=(p+1)%len(ref["ids"])
        assert get(mini["run"],"neuron",address=sample["address"],position=other).json()["after"] is None
        assert get(mini["run"],"frame",position=p,layer=i).json()["final"] is None
        assert get(mini["run"],"events").json()==[]
        wire=get(light["run"],"colors",sampled="true",compact="true",layers=f"0,{i}",position=p)
        assert wire.headers["X-Color-Format"]=="sparse-v2"
        offset=0
        for layer in sorted({0,i}):
            count=int.from_bytes(wire.content[offset:offset+4],"little");offset+=4
            ids=np.frombuffer(wire.content,"<u4",count,offset);offset+=4*count
            values=np.frombuffer(wire.content,"<f4",count,offset);offset+=4*count
            assert np.array_equal(ids,g.channels_at(layer,p))
            np.testing.assert_array_equal(values,g[f"post/{layer}"][p,ids])
        assert offset==len(wire.content)
    size=lambda m:sum(f.stat().st_size for f in run_dir(m["run"]).rglob("*") if f.is_file())
    assert all(size(m)==m["stored_bytes"] for m in (ref,light,mini))
    return dict(model=key,layers=len(ref["layers"]),tokens=len(ref["ids"]),positions_checked=checks,global_limit=limit,light_budget_kib=128,
                full_bytes=size(ref),compact_bytes=size(light),minimal_bytes=size(mini),ranked=ranks)

if __name__=="__main__":
    key=sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="ms-importance-") as loc:
        os.environ["MODEL_SANDBOX_STATE"]=loc;os.environ["MODEL_SANDBOX_DEVICE"]="cpu"
        db=Path(os.environ["LOCALAPPDATA"])/"ModelSandbox/fingerprints.sqlite"
        if db.is_file():
            with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as src,closing(sqlite3.connect(Path(loc)/db.name)) as dst:src.backup(dst)
        verify_edited_peaks(loc)
        result=verify(key)
    Path("evidence",f"important-{key}.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)
