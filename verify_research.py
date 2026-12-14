import io
import json
import time
import uuid
import zipfile
from pathlib import Path

import httpx

from sandbox.sdk import Client


def main():
    c=Client()
    runs=[c.wait(c.run(dict(model="tiny",prompt=p,capture=dict(profile="full",layers=[1]))))["run"] for p in
          ["河水向东流过山谷。","树木生长在山上。","河面上结了冰。","岩石覆盖山坡。"]]
    fits={}
    for method in ("sae","probe","tuned_lens"):
        body=dict(method=method,discovery=runs[:2],holdout=runs[2:],layer=1,steps=4,labels=dict(zip(runs,[1,0,1,0])))
        fits[method]=c.wait(c.call("POST","fits",body)["job"])
    flow=json.loads(Path("evidence/workflow.json").read_text(encoding="utf8"))
    evaluation=c.wait(c.call("POST","evaluations",dict(model="tiny",compare_model=flow["checkpoint"],
                      prompts=["山川","树木"],completions=["相连。","生长。"]))["job"])
    tracking=c.call("POST",f"runs/{runs[0]}/track")
    spec={"model":"tiny","prompt":"风吹过水面。","steps":0,"capture":{"profile":"full"}}
    key=uuid.uuid4().hex
    j=c.run(spec,key)
    assert c.run(spec,key)==j
    done=c.wait(j)
    events=c.call("GET",f"runs/{j}/events",limit=2)
    more=c.call("GET",f"runs/{j}/events",after=events[-1]["seq"],limit=2)
    assert more[0]["seq"]==events[-1]["seq"]+1
    with httpx.Client(base_url=c.url,trust_env=False,timeout=60) as h:
        resp=h.get(f"runs/{j}/export")
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as archive:
            import hashlib
            checksums=json.loads(archive.read("SHA256.json"))
            assert all(hashlib.sha256(archive.read(k)).hexdigest()==v for k,v in checksums.items())
    cancel=c.run({"prompt":"山川与河流。","steps":32})
    c.call("POST",f"jobs/{cancel}/cancel")
    for _ in range(120):
        state=c.call("GET","jobs/"+cancel)
        if state["status"]=="cancelled":break
        time.sleep(.2)
    assert state["status"]=="cancelled"
    after=c.wait(c.run(spec))["run"]
    assert c.call("GET","compare",a=after,b=j,position=1)["total_variation"]==0
    out=dict(fits=fits,evaluation=evaluation,mlflow=tracking,cancelled=cancel,no_op_after_cancel=True,export_verified_files=len(checksums),event_resume=True)
    Path("evidence/research-workflow.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
    print("Verified research fits, paired evaluation, MLflow, export, cancellation and event resume")


if __name__=="__main__":main()
