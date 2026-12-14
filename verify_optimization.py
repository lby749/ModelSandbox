"""Measure paired projection paths on identical recorded residuals and verify the wire format."""
import gc
import json
import statistics
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import torch
from sandbox.engine import arrays,layer_summaries,record,summary
from sandbox.models import Runtime,SnapshotUnembed
from sandbox.sdk import Client


@torch.inference_mode()
def benchmark_model(key,run,layer,length):
    r=Runtime(key)
    g=arrays(run)
    h=torch.from_numpy(g[f"residual/{layer}"][:length]).to(dtype=r.model.lm_head.weight.dtype,device=r.device)
    target=record(run)["ids"][1]
    r.lens(h[:1])
    from tuned_lens.nn.lenses import LogitLens
    ref=LogitLens(SnapshotUnembed(r))
    def one():
        return [summary(ref(x[None,None],layer)[0,0].softmax(-1),r,target) for x in h]
    def many():
        return list(layer_summaries(h,r,target))
    a,b=one(),many()
    errors=[]
    by_field={"top_probability":0.,"p":0.,"other":0.,"entropy":0.}
    for left,right in zip(a,b):
        assert [v["id"] for v in left["top"]]==[v["id"] for v in right["top"]]
        assert left["rank"]==right["rank"]
        top=max(abs(x["p"]-y["p"]) for x,y in zip(left["top"],right["top"]))
        by_field["top_probability"]=max(by_field["top_probability"],top)
        errors.append(top)
        for field in ("p","other","entropy"):
            delta=abs(left[field]-right[field])
            errors.append(delta)
            by_field[field]=max(by_field[field],delta)
    assert max(errors)<1e-5 and len(a)==len(b)==len(h),(key,by_field)
    times={"upstream_scalar":[],"integrated":[]}
    for repeat in range(7):
        candidates=[("upstream_scalar",one),("integrated",many)]
        if repeat%2:candidates.reverse()
        for name,fn in candidates:
            start=time.perf_counter();fn();times[name].append(time.perf_counter()-start)
    med={name:statistics.median(data) for name,data in times.items()}
    result=dict(model=key,snapshot=r.meta["snapshot"],run=run,layer=layer,positions=len(h),device=r.device,dtype=str(h.dtype),
                max_summary_error=max(errors),max_error_by_field=by_field,matching_top8_ids_and_target_ranks=True,median_seconds=med,
                speedup=med["upstream_scalar"]/med["integrated"],repetitions=7)
    return result


def main():
    evidence=Path("evidence")
    long=json.loads((evidence/"long-record.json").read_text(encoding="utf8"))
    platforms=json.loads((evidence/"platform-acceptance.json").read_text(encoding="utf8"))
    bridge=json.loads((evidence/"upstream-integration.json").read_text(encoding="utf8"))
    models=[]
    for args in [("tiny",long["run"],0,128),("qwen",bridge["TransformerLens"]["run"],0,16),
                 ("gemma3-4b",platforms["gemma3-4b"]["baseline"],17,16)]:
        models.append(benchmark_model(*args))
        gc.collect()
    run=platforms["granite-moe"]["baseline"]
    m=record(run)
    times=[[],[]]
    with httpx.Client(base_url=Client().url,trust_env=False,timeout=120) as h:
        for normalized in (False,True):
            for i in range(7):
                responses={}
                modes=[False,True] if i%2==0 else [True,False]
                for compact in modes:
                    params={"position":2,"standardized":normalized}
                    if compact:params.update(compact=True,layers="1")
                    t=time.perf_counter();res=h.get(f"runs/{run}/colors",params=params);duration=time.perf_counter()-t
                    res.raise_for_status();responses[compact]=res
                    if not normalized:times[int(compact)].append(duration)
                old=np.frombuffer(responses[False].content,dtype="<f4").reshape(m["model"]["layers"],-1)
                new=np.frombuffer(responses[True].content,dtype="<f4")
                assert responses[True].headers["X-Layer-Indices"]=="1" and np.array_equal(old[1],new,equal_nan=True)
    old_size=len(responses[False].content);new_size=len(responses[True].content)
    out=dict(projection=models,colors=dict(model="granite-moe",run=run,layer=1,old_bytes=old_size,new_bytes=new_size,
             reduction=1-new_size/old_size,raw_and_standardized_equal_including_nan=True,
             full_median_seconds=statistics.median(times[0]),compact_median_seconds=statistics.median(times[1])))
    (evidence/"optimization.json").write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding="utf8")
    print([(r["model"],r["speedup"],r["max_summary_error"]) for r in models],new_size,old_size)


if __name__=="__main__":main()
