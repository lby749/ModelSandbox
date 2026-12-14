"""Bit-level BF16 edge cases and full/compact end-to-end checks against FP32 captures."""
import json
import os
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import numpy as np


def codec_checks():
    import torch
    from sandbox import bf16
    from sandbox.compact_capture import encode_stages,CompactArrays
    from sandbox.contracts import Capture
    from sandbox.full_capture import FullWriter,FullArrays
    words=np.array([0,0x80000000,0x3f807fff,0x3f808000,0x3f808001,0x3f818000,0xbf818000,
                    0x3fff8000,0x8000,0x8001,0x18000,0x7f800000,0xff800000,0x7f800001,
                    0x7fffffff,0x7f7f8000,0xff7fffff],dtype=np.uint32)
    x=words.view(np.float32)
    expected=[0,0x8000,0x3f80,0x3f80,0x3f81,0x3f82,0xbf82,0x4000,0,1,2,0x7f80,0xff80]
    codes=bf16.encode(x);np.testing.assert_array_equal(codes[:13],expected)
    assert np.isnan(bf16.decode(codes)[13:15]).all()
    assert list(codes[15:])==[0x7f80,0xff80]
    all_codes=np.arange(65536,dtype=np.uint16)
    np.testing.assert_array_equal(bf16.encode(bf16.decode(all_codes)),all_codes)
    width=len(x)*2
    with tempfile.TemporaryDirectory() as tmp:
        dst=Path(tmp);channels=list(range(0,width,2));positions={0,2}
        def legacy(path,pre,post,ids,tokens,shape):
            fields=dict(layers=np.array([0]),channels=np.array(ids),positions=np.array(tokens),shape=np.array(shape),precision="bf16")
            encode_stages(fields,{"pre":pre[None],"post":post[None]},len(tokens),"bf16",False)
            np.savez_compressed(path,**fields)
            return CompactArrays(path)
        observed=np.stack([x,x])
        reader=legacy(dst/"compact.npz",observed,observed,channels,[0,2],(3,width))
        rounded=bf16.decode(codes);rounded[15:]=x[15:]
        np.testing.assert_array_equal(reader["post/0"][2,channels],rounded)
        assert np.isnan(reader["post/0"][1]).all() and np.isnan(reader["post/0"][2,1::2]).all()
        for j in np.flatnonzero(np.isfinite(x)):
            assert abs(float(rounded[j])-float(x[j]))<=reader.error_bound(0,2,channels[j])
        before=np.array([0,0x7fc10000],np.uint32).view(np.float32).reshape(1,2)
        after=np.array([0x80000000,0xffc20000],np.uint32).view(np.float32).reshape(1,2)
        recovered=legacy(dst/"signs.npz",before,after,[0,1],[0],(1,2))["post/0"][:]
        np.testing.assert_array_equal(recovered.view(np.uint32),after.view(np.uint32))
        writer=FullWriter(dst,"bf16",channels)
        post=writer.create_array("post/0",(3,width),"float32")
        post.oindex[[0,2],channels]=np.stack([x,x]);writer.finish(3)
        z=FullArrays(dst)
        assert z["post/0"][2,channels].view(np.uint32).tolist()==words.tolist()
        assert np.isnan(z["post/0"][1]).all()


def verify(key):
    from fastapi.testclient import TestClient
    from sandbox import bf16
    from sandbox.contracts import Experiment
    from sandbox.engine import arrays,execute,record,run_dir
    from sandbox.models import Runtime
    from sandbox.service import app
    runtime=Runtime(key)
    def run(cap):
        job=uuid4().hex
        spec=Experiment(model=key,prompt="Hello.",backend="native",capture=cap)
        execute(job,spec,runtime,lambda _:None)
        m=record(job);size=sum(p.stat().st_size for p in run_dir(job).rglob("*") if p.is_file())
        assert size==m["stored_bytes"]
        return m,arrays(job)
    ref,z=run({"profile":"full","precision":"fp32"})
    report=dict(model=key,tokens=len(ref["ids"]),layers=len(ref["layers"]),full_fp32_bytes=ref["stored_bytes"])
    with TestClient(app) as c:
        for profile in ("full","compact"):
            m,g=run({"profile":profile,"precision":"bf16"})
            assert m["ids"]==ref["ids"]
            n=changed=0;max_error=0.
            fields=("pre","post","ffn_output","block_input","residual","route_ids","route_weights") if profile=="full" else ("pre","post","route_ids","route_weights")
            for layer in m["layers"]:
                for field in fields:
                    name=f"{field}/{layer}"
                    if name not in z:continue
                    orig=z[name][:];got=g[name][:]
                    if field.startswith("route"):
                        assert orig.tobytes()==got.tobytes();continue
                    if profile=="compact":
                        orig=np.concatenate([row[g.channels_at(layer,p)] for p,row in enumerate(orig)]);got=np.concatenate([row[g.channels_at(layer,p)] for p,row in enumerate(got)])
                    valid=np.isfinite(orig)
                    assert np.array_equal(valid,np.isfinite(got))
                    a=orig[valid];b=got[valid];rounded=bf16.decode(bf16.encode(a))
                    assert np.all((b==rounded)|(b==a)) and (profile=="full" or np.array_equal(b,rounded))
                    if len(a):max_error=max(max_error,float(np.abs(a.astype(float)-b).max()))
                    n+=len(a);changed+=np.count_nonzero(a!=b)
                if profile=="full":assert z["final"][:].tobytes()==g["final"][:].tobytes()
            pos=0;addr="L0N0" if not runtime.meta.get("expert_width") else "L0E0N0"
            response=c.get(f"/api/runs/{m['run']}/neuron",params=dict(address=addr,position=pos))
            response.raise_for_status();v=response.json()
            if v["execution"]=="executed":
                assert abs(v["after"]-float(z["post/0"][pos,0]))<=v["storage_error_bound"]
            report[profile]=dict(bytes=m["stored_bytes"],finite_values=int(n),rounded_values=int(changed),max_abs=max_error,
                                 channels_per_layer=runtime.meta["width"] if profile=="full" else m["capture_format"]["top_channels"])
    return report

if __name__=="__main__":
    key=sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="ms-bf16-") as folder:
        os.environ["MODEL_SANDBOX_STATE"]=folder;os.environ["MODEL_SANDBOX_DEVICE"]="cpu"
        db=Path(os.environ["LOCALAPPDATA"])/"ModelSandbox/fingerprints.sqlite"
        if db.is_file():
            with closing(sqlite3.connect(db.as_uri()+"?mode=ro",uri=True)) as src, closing(sqlite3.connect(Path(folder)/db.name)) as dest:src.backup(dest)
        codec_checks();result=verify(key)
    Path("evidence",f"bf16-{key}.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)
