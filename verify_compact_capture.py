"""Measure physical record bytes and the numerical error of paired captures on real weights."""
import gzip
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np


def verify(key):
    from uuid import uuid4
    from fastapi.testclient import TestClient
    from sandbox.service import app
    from sandbox.contracts import Experiment
    from sandbox.engine import arrays,execute,record,run_dir
    from sandbox.models import Runtime
    r=Runtime(key)
    base={"model":key,"prompt":"Hello.","backend":"native"}
    def run(cap=None,**extra):
        spec=Experiment(**base,**extra,**({"capture":cap} if cap else {}))
        job=uuid4().hex;execute(job,spec,r,lambda _:None)
        m=record(job)
        size=sum(f.stat().st_size for f in run_dir(job).rglob("*") if f.is_file())
        assert size==m["stored_bytes"]
        return m,arrays(job)
    ref,full=run({"profile":"full"})
    result={"model":key,"tokens":len(ref["ids"]),"layers":len(ref["layers"]),"full_bytes":ref["stored_bytes"],"records":[]}
    with TestClient(app) as c:
        for precision in ("int8","fp16","fp32"):
            m,g=run(None if precision=="int8" else {"precision":precision})
            assert m["ids"]==ref["ids"] and m["layers"]==ref["layers"] and "final" not in g
            assert m["stored_bytes"]<1024**2
            wire=c.get(f"/api/runs/{m['run']}/colors",params={"position":0,"compact":True,"sampled":True,"layers":"0"})
            wire.raise_for_status()
            count=int(np.frombuffer(wire.content[:4],dtype="<u4")[0])
            ids=np.frombuffer(wire.content[4:4+4*count],dtype="<u4")
            vals=np.frombuffer(wire.content[4+4*count:],dtype="<f4")
            assert wire.headers["X-Color-Format"]=="sparse-v2" and np.array_equal(ids,g.channels_at(0,0))
            np.testing.assert_allclose(vals,g["post/0"][0,ids],equal_nan=True)
            highest=0.
            for i in m["layers"]:
                for stage in ("pre","post"):
                    observed=g[f"{stage}/{i}"][:]
                    expected=full[f"{stage}/{i}"][:]
                    for p in range(len(m["ids"])):
                        cols=g.channels_at(i,p)
                        mask=np.isfinite(expected[p,cols])
                        assert np.array_equal(np.isfinite(observed[p,cols]),mask)
                        if not mask.any():continue
                        a=expected[p,cols[mask]];b=observed[p,cols[mask]]
                        err=float(np.abs(a-b).max());highest=max(highest,err)
                        bound=float(np.abs(a).max())*({"int8":.5/127+1e-6,"fp16":.00025,"fp32":0}[precision])
                        assert err<=bound+1e-7,(i,precision,err,bound)
            row=c.get(f"/api/runs/{m['run']}/frame",params={"layer":0,"position":0}).json()
            baseline=c.get(f"/api/runs/{ref['run']}/frame",params={"layer":0,"position":0}).json()
            assert row["lens"] is None and row["final"]==baseline["final"]
            unmeasured=np.setdiff1d(np.arange(r.meta["width"]),g.channels_at(0,0))
            if len(unmeasured) and not r.meta.get("expert_width"):
                unit=c.get(f"/api/runs/{m['run']}/neuron",params={"position":0,"address":f"L0N{unmeasured[0]}"}).json()
                assert unit["execution"]=="not_captured" and unit["after"] is None
            result["records"].append(dict(precision=precision,bytes=m["stored_bytes"],max_channels_per_layer_position=m["capture_format"]["top_channels"],max_absolute_error=highest))
            if precision=="int8":default=m
        parent=default["run"]
        if key=="tiny":
            branch,g=run(None,parent=parent,rules=[dict(op="clamp",value=3,upper=3,address="L0N13",position=1)])
            assert 13 in g.channels_at(0,1)
            pinned,forced=run({"channels":[0]},rules=[dict(op="clamp",value=2,upper=2,address="L0N13",position=1)])
            assert 13 in forced.channels_at(0,1)
            pin=c.get(f"/api/runs/{pinned['run']}/neuron",params={"address":"L0N13","position":1}).json()
            assert pin["execution"]=="executed" and abs(pin["after"]-2)<=pin["storage_error_bound"]
            obs=c.get(f"/api/runs/{branch['run']}/observation",params={"address":"L0N13","position":1}).json()
            assert obs["prediction"]["total_variation"] is None
            last,g=run({"positions":[1],"channels":[0,13],"precision":"fp32"})
            assert np.isnan(g["pre/0"][0,13]) and g["pre/0"][1,13]==full["pre/0"][1,13]
            result["sparse_coordinates_and_branch"]=True
            long,g=run(None,input_ids=[1]+[310]*511)
            assert len(long["ids"])==512 and long["stored_bytes"]<1024**2
            result["tokens_512_default_bytes"]=long["stored_bytes"]
    return result

if __name__=="__main__":
    key=sys.argv[1] if len(sys.argv)>1 else "tiny"
    with tempfile.TemporaryDirectory(prefix="ms-compact-") as loc:
        os.environ["MODEL_SANDBOX_STATE"]=loc
        os.environ["MODEL_SANDBOX_DEVICE"]="cpu"
        result=verify(key)
    Path("evidence",f"compact-{key}.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)
