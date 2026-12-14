"""Compare real forwards using an archived copy of the previous engine.py and the new writer."""
import importlib.util
import json
import os
from pathlib import Path
from contextlib import closing
import sys
import tempfile
from uuid import uuid4
from unittest.mock import patch

import numpy as np


def check_codebook():
    from sandbox import fp4
    # A peak of six makes the normalized code values equal to the input values.
    v=np.array([[0,-0.,.25,.75,1.25,1.75,2.5,3.5,5,-6,np.nan,np.inf,-np.inf]],np.float32)
    expected=np.array([[0,-0.,0,1,1,2,2,4,4,-6,np.nan,np.inf,-np.inf]],np.float32)
    codes,peaks,special=fp4.encode(v)
    assert codes.shape==(1,7) and special.shape==(1,4)
    restored=fp4.decode(codes,peaks,np.arange(v.shape[1]),special)
    np.testing.assert_array_equal(restored,expected)
    assert np.signbit(restored[0,1])
    a=np.zeros((1,65),np.float32);a[0,1]=.0005;a[0,40]=65536;a[0,64]=-7
    codes,peaks,special=fp4.encode(a)
    assert peaks.shape==(1,3) and special is None
    np.testing.assert_array_equal(a,fp4.decode(codes,peaks,np.arange(65),special))


def verify(key,legacy_path):
    check_codebook()
    from fastapi.testclient import TestClient
    from sandbox.service import app
    from sandbox.models import Runtime
    from sandbox.contracts import Experiment
    from sandbox.engine import execute,record,arrays,run_dir
    from sandbox.fp4 import BLOCK
    original=importlib.util.spec_from_file_location("sandbox._previous_writer",legacy_path)
    old=importlib.util.module_from_spec(original)
    # The archived engine imports its retired compact writer even for full FP32.
    # Fail if the reference actually calls it so the full run stays an independent oracle.
    with patch("sandbox.compact_capture.CaptureBuffer",create=True,side_effect=AssertionError("expected full FP32")):
        original.loader.exec_module(old)
    runtime=Runtime(key)

    def run(writer,precision,**extra):
        job=uuid4().hex
        capture=extra.pop("capture",{})
        request=Experiment(model=key,prompt="Hello.",backend="native",capture={"profile":"full","precision":precision,**capture},**extra)
        writer(job,request,runtime,lambda _:None)
        return record(job),arrays(job)

    legacy,z=run(old.execute,"fp32")
    names=["final"]+[f"{name}/{i}" for i in legacy["layers"] for name in ("pre","post","residual","block_input","ffn_output","route_ids","route_weights") if f"{name}/{i}" in z]
    out={"model":key,"tokens":len(legacy["ids"]),"layers":len(legacy["layers"]),"legacy_bytes":legacy["stored_bytes"],"tensors_compared":len(names)}
    with TestClient(app) as client:
        def get(path,**params):
            r=client.get("/api/"+path,params=params);r.raise_for_status();return r.json()
        for precision in ("fp32","fp16","int8","fp4"):
            m,g=run(execute,precision)
            actual=sum(p.stat().st_size for p in run_dir(m["run"]).rglob("*") if p.is_file())
            assert m["stored_bytes"]==actual and actual<legacy["stored_bytes"] and m["ids"]==legacy["ids"]
            max_abs=0.;sq=0.;total=0
            for name in names:
                a,b=z[name][:],g[name][:]
                assert a.shape==b.shape and a.dtype==b.dtype
                if precision=="fp32" or name=="final" or name.startswith("route_"):
                    assert a.tobytes()==b.tobytes(),name
                    continue
                assert np.array_equal(np.isnan(a),np.isnan(b))
                for start in range(0,a.shape[1],BLOCK):
                    orig=a[:,start:start+BLOCK].astype(float);recovered=b[:,start:start+BLOCK]
                    mask=np.isfinite(orig)
                    err=np.where(mask,np.abs(orig-recovered),0)
                    peak=np.max(np.where(mask,np.abs(orig),0),axis=-1,keepdims=True)
                    bound={"fp4":1/6,"int8":.5/127,"fp16":2**-12}[precision]
                    assert (err<=peak*(bound+1.3e-7)+1e-44).all(),name
                    max_abs=max(max_abs,float(err.max()));sq+=(err**2).sum();total+=mask.sum()
            ids=legacy["ids"];target=int(np.argmin(z["final"][0]))
            cmp=get("compare",a=legacy["run"],b=m["run"],position=0,target=target)
            assert cmp["total_variation"]==0 and cmp["after"]==float(z["final"][0,target])
            assert get(f"runs/{m['run']}/frame",position=0,layer=0)==get(f"runs/{legacy['run']}/frame",position=0,layer=0)
            out[precision]=dict(bytes=actual,max_abs=max_abs,rmse=float(np.sqrt(sq/max(1,total))),exact_vocab=True)
        m,light=run(execute,"fp4",capture={"profile":"compact"})
        assert m["capture_format"]["precision"]=="fp4" and m["ids"]==legacy["ids"]
        largest=0.
        for i in legacy["layers"]:
            for p in range(len(m["ids"])):
                cols=light.channels_at(i,p)
                ref=z[f"post/{i}"][int(p),:][cols]
                rounded=light[f"post/{i}"][int(p),cols]
                assert np.array_equal(np.isnan(rounded),np.isnan(ref))
                for j in range(0,len(ref),BLOCK):
                    mask=np.isfinite(ref[j:j+BLOCK])
                    if mask.any():
                        err=np.abs(rounded[j:j+BLOCK][mask]-ref[j:j+BLOCK][mask]).max()
                        assert err<=light.error_bound(i,p,cols[j])+1e-7
                        largest=max(largest,float(err))
        out["compact_fp4"]=dict(bytes=m["stored_bytes"],channels_per_layer=m['capture_format']['top_channels'],max_abs=largest)
        if key=="tiny":
            sparse,store=run(execute,"fp4",capture={"layers":[0],"positions":[0,2],"channels":[3,19]},rules=[dict(op="zero",address="L0N3",position=2)])
            for pos,n,state in [(2,3,"executed"),(1,3,"not_captured"),(2,4,"not_captured")]:
                v=get(f"runs/{sparse['run']}/neuron",address=f"L0N{n}",position=pos)
                assert v["execution"]==state and v["after"]==(0. if state=="executed" else None)
            stats,_=run(execute,"fp4",capture={"statistics_only":True})
            assert get(f"runs/{stats['run']}/neuron",address="L0N0",position=1)["after"] is None
    return out

if __name__=="__main__":
    key=sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="ms-full-codec-") as folder:
        os.environ["MODEL_SANDBOX_STATE"]=folder;os.environ["MODEL_SANDBOX_DEVICE"]="cpu"
        # Reuse immutable weight fingerprints already computed on this machine.
        import sqlite3
        db=Path(os.environ["LOCALAPPDATA"])/"ModelSandbox/fingerprints.sqlite"
        if db.is_file():
            with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as src, closing(sqlite3.connect(Path(folder)/db.name)) as dst:src.backup(dst)
        results=verify(key,sys.argv[2])
    Path("evidence",f"full-storage-{key}.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    print(results)
