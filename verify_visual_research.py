"""Exercise research displays against real tiny-model forwards in an isolated workspace."""
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq
from fastapi.testclient import TestClient


def verify(client):
    def get(path,**params):
        res=client.get("/api/"+path,params=params)
        res.raise_for_status()
        return res

    def submit(kind,body):
        reply=client.post("/api/"+kind,json=body)
        reply.raise_for_status()
        job=reply.json()["job"]
        for _ in range(600):
            item=get("jobs/"+job).json()
            if item["status"]=="complete":return item["result"]
            if item["status"] in ("interrupted","failed","cancelled"):raise RuntimeError(item["message"])
            time.sleep(.1)
        raise TimeoutError(job)

    common=dict(model="tiny",prompt="河流",backend="native",input_ids=[1,310,311,312],input_prompt_length=2)
    prior_rule={"op":"add","address":"L0N3","value":2,"position":1}
    parent=submit("experiments",{**common,"rules":[prior_rule],"capture":{"profile":"full","layers":[0],"channels":[3],"positions":[0,1,3]}})["run"]
    child=submit("experiments",{**common,"input_ids":[1,310,333,334,335],"parent":parent,
                               "rules":[prior_rule,{"op":"zero","address":"L0N3","position":1}],"capture":{"profile":"full","layers":[0,1]}})["run"]
    def read(pos,addr="L0N3",download=False):
        return get("runs/"+child+"/observation",address=addr,position=pos,download=download).json()
    paired=read(1,download=True)
    assert paired["reason"] is None and paired["first_divergence"]==2
    assert paired["current"]["after"]==0 and paired["reference"]["after"]!=0
    assert paired["activation_delta"]==-paired["reference"]["after"]
    assert not np.isclose(paired["reference"]["after"],paired["current"]["before"])
    assert paired["current_run"]["token_ids_through_position"]==paired["parent_run"]["token_ids_through_position"]==[1,310]
    assert paired["current_run"]["snapshot"]==paired["parent_run"]["snapshot"]
    assert read(2)["prediction"] is None and "Token 2" in read(2)["reason"]
    assert "止于 Token 3" in read(4)["reason"] and read(4)["reference"] is None
    assert read(1,"L1N3")["reference"]["execution"]=="layer_not_captured"
    assert read(1,"L0N5")["reference"]["execution"]=="not_captured" and read(1,"L0N5")["activation_delta"] is None
    for pos in (2,4):
        raw=np.frombuffer(get("runs/"+child+"/colors",position=pos,compact="true",layers="0").content,dtype="<f4")
        assert np.isfinite(raw).all()
    series=get("runs/"+parent+"/neuron",address="L0N3",position=1).json()["series"]
    assert series[2] is None and len(series)==4
    child_colors=np.frombuffer(get("runs/"+child+"/colors",position=1,compact=True,layers="0",standardized=True,calibration=parent).content,dtype="<f4")
    parent_colors=np.frombuffer(get("runs/"+parent+"/colors",position=1,compact=True,layers="0",standardized=True,calibration=parent).content,dtype="<f4")
    assert np.isfinite(child_colors[3]) and np.isfinite(parent_colors[3])
    study=submit("studies",dict(model="tiny",address="L0N3",prompts=["河水","海洋"],holdout=["湖面"],target=310,doses=[-1,0,1]))
    saved=get("studies/"+study["study"]).json()
    assert saved==study and get("studies",model="tiny",address="L0N3").json()[0]["study"]==study["study"]
    raw=pq.read_table(__import__('io').BytesIO(get("studies/"+study["study"]+"/evidence").content)).to_pylist()
    assert study["evidence_version"]==2
    for prompt in ("河水","海洋","湖面"):
        observed_run=submit("experiments",{"model":"tiny","prompt":prompt,"capture":{"profile":"full","layers":[0]}})["run"]
        for row in [r for r in raw if r["dose"]==0 and r["prompt"]==prompt]:
            actual=get("runs/"+observed_run+"/neuron",position=row["position"],address="L0N"+str(row["channel"])).json()
            assert np.isclose(row["activation"],actual["after"],atol=1e-6)
    duplicate=client.post("/api/studies",json=dict(model="tiny",address="L0N3",prompts=["河水"],target=310,doses=[0,0]))
    assert duplicate.status_code==422
    for row in study["stats"]:
        grouped=[r for r in raw if r["dose"]==row["dose"] and r["split"]==row["split"]]
        for label,key in (("target","mean_delta"),("matched_random","control_mean_delta")):
            assert np.isclose(np.mean([r["p"]-r["baseline"] for r in grouped if r["kind"]==label]),row[key])
        assert (row["bootstrap95"] is None)==(row["n"]==1)
    return dict(passed=True,parent=parent,child=child,test_state="temporary",paired_delta=paired["activation_delta"],
                prefix_at_position=paired["current_run"]["token_ids_through_position"],divergence=2,parent_last_token=3,
                missing_sample=series[2],sparse_layer_checked=True,same_z_reference=True,study_prompts=3,
                study_rows=len(raw),checked_target_and_control_means=len(study["stats"])*2)


if __name__=="__main__":
    with tempfile.TemporaryDirectory(prefix="ms-research-") as folder:
        os.environ["MODEL_SANDBOX_STATE"]=folder
        from sandbox.service import app
        with TestClient(app) as client:result=verify(client)
    Path("evidence/visual-research.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(result)
