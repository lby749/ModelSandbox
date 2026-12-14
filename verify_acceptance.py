import json
import time
from pathlib import Path

import httpx
import numpy as np

from sandbox.sdk import Client


def main():
    c=Client()
    report={}
    def run(spec):return c.wait(c.run({**spec,"capture":{"profile":"full",**spec.get("capture",{})}}),timeout=1800)["run"]
    for key,layer in (("gemma3-4b",17),("granite-moe",1)):
        base=run(dict(model=key,prompt="Water flows through the valley.",capture=dict(layers=[layer])))
        m=c.call("GET","runs/"+base)
        pos=m["prompt_length"]-1
        addr=c.call("GET",f"runs/{base}/candidates",position=pos,limit=1)[0]["address"]
        profile=c.call("GET",f"runs/{base}/neuron",position=pos,address=addr)
        frame=c.call("GET",f"runs/{base}/frame",position=pos,layer=layer)
        assert abs(sum(x["p"] for x in frame["final"]["top"])+frame["final"]["other"]-1)<1e-5
        b=run({**m["spec"],"parent":base,"rules":[dict(address=addr,op="zero",position=pos)]})
        diff=c.call("GET","compare",a=base,b=b,position=pos)
        assert diff["total_variation"]>0
        value=c.call("GET",f"runs/{b}/neuron",position=pos,address=addr)
        assert value["after"]==0 and profile["after"]!=0
        report[key]=dict(baseline=base,branch=b,address=addr,position=pos,activation=profile["after"],effect=diff,
                         device=m["device"],seconds=m["seconds"],estimated_bytes=m["estimated_bytes"])
        if key=="granite-moe":
            missing=next(e for e in range(m["model"]["experts"]) if e not in profile["route_ids"])
            un=c.call("GET",f"runs/{base}/neuron",position=pos,address=f"L{layer}E{missing}N0")
            assert un["after"] is None and un["execution"]=="unrouted"
            report[key]["routes"]=profile["route_ids"]
        Path("evidence/platform-acceptance.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    s=run(dict(prompt="群山相连，河流穿过。",capture=dict(layers=[0],channels=[1,3],every=2)))
    a=c.call("GET",f"runs/{s}/neuron",address="L0N1",position=2)
    assert a["execution"]=="executed"
    for addr,pos in (("L0N0",2),("L0N1",1)):
        assert c.call("GET",f"runs/{s}/neuron",address=addr,position=pos)["execution"]=="not_captured"
    stat=run(dict(prompt="河流",capture=dict(layers=[1],statistics_only=True)))
    assert c.call("GET",f"runs/{stat}/neuron",address="L1N2",position=1)["after"] is None
    rq=c.run(dict(prompt="观察暂停与恢复。",steps=12))
    c.call("POST",f"jobs/{rq}/pause",paused=True)
    for _ in range(120):
        status=c.call("GET","jobs/"+rq)
        if status["status"]=="paused":break
        time.sleep(.1)
    assert status["status"]=="paused",status
    c.call("POST",f"jobs/{rq}/pause",paused=False)
    c.wait(rq)
    rr=json.loads(Path("evidence/research-workflow.json").read_text(encoding="utf8"))["fits"]["tuned_lens"]
    sample=rr["spec"]["holdout"][0]
    position=rr["metrics"]["holdout_estimates"][sample]["position"]
    tuned=c.wait(c.call("POST","lenses",dict(run=sample,fit=rr["fit"],position=position))["job"])
    assert tuned["top"]==rr["metrics"]["holdout_estimates"][sample]["top"]
    report.update(sparse_capture=s,statistics_only=stat,paused_resumed=rq,tuned_lens_lookup=tuned["fit"])
    base=report["granite-moe"]["baseline"]
    with httpx.Client(timeout=60,trust_env=False) as h:
        start=time.perf_counter()
        buf=h.get(c.url+f"runs/{base}/colors",params={"position":0})
        buf.raise_for_status()
        report["binary_slice"]=dict(bytes=len(buf.content),seconds=time.perf_counter()-start,
                                    layout="little-endian FP32 [layer, flattened expert/channel]")
    Path("evidence/platform-acceptance.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    print("Architecture integration, sparse capture, pause/resume and fitted lens passed")


if __name__=="__main__":main()
