"""Check that architecture browsing is read-only and a full capture produces measured data."""
import json
import os
from pathlib import Path
import tempfile
import time

from fastapi.testclient import TestClient

def verify():
    from sandbox import jobs,models
    from sandbox.service import app
    with TestClient(app) as client:
        def count():
            with jobs.db() as con:return con.execute("SELECT count(*) FROM jobs").fetchone()[0]
        def run(spec):
            submitted=client.post("/api/experiments",json=spec);submitted.raise_for_status()
            job=submitted.json()["job"]
            for _ in range(500):
                data=client.get("/api/jobs/"+job).json()
                if data["status"]=="complete":return client.get("/api/runs/"+job).json()
                if data["status"] in ("failed","cancelled","interrupted"):raise RuntimeError(data["message"])
                time.sleep(.08)
            raise TimeoutError(job)
        dims={}
        for key in ("tiny","qwen35-4B","granite-moe","gemma3-4b"):
            res=client.get(f"/api/model/{key}/structure");res.raise_for_status()
            dims[key]=res.json()["layers"]
        assert count()==0 and jobs.runtime is None and not (models.STATE/"runs").exists()
        saved={"background":"#24262a","training":"#d3ab87","canvas":"#141619"}
        assert client.put("/api/settings/colors",json=saved).json()==saved
        assert client.put("/api/settings/colors",json={"canvas":"garbage"}).status_code==422
    with TestClient(app) as client:
        assert client.get("/api/settings/colors").json()==saved
        narrow=run({"model":"tiny","prompt":"河流","capture":{"profile":"full","layers":[0]}})
        spec=narrow["spec"]
        broad=run({**spec,"capture":{**spec["capture"],"layers":None,"channels":None,"positions":None,"every":1,"statistics_only":False}})
        assert broad["layers"]==list(range(dims["tiny"])) and broad["ids"]==narrow["ids"]
        assert broad["spec"]["parent"]==narrow["spec"]["parent"]
        a=client.get(f"/api/runs/{narrow['run']}/neuron",params={"address":"L0N3","position":1}).json()["after"]
        b=client.get(f"/api/runs/{broad['run']}/neuron",params={"address":"L0N3","position":1}).json()["after"]
        assert a is not None and a==b
        legacy={"run":narrow["run"],"address":"L0N3","tag":"旧标签","level":"观察","note":"旧版未记录位置","position":None}
        assert client.post("/api/labels",json={**legacy,"expected":None}).status_code==200
        deletion={**legacy,"remove":True,"expected":legacy}
        assert client.post("/api/labels",json=deletion).json()["labels"]==[]
        restored=client.post("/api/labels",json={**legacy,"expected":None}).json()["labels"]
        assert restored==[legacy]
        assert client.post("/api/labels",json={**deletion,"expected":None}).status_code==422
        assert client.post("/api/labels",json=deletion).json()["labels"]==[]
        return dict(passed=True,legacy_label_null_roundtrip=True,stale_label_undo_rejected=True,config_layer_counts=dims,preview_jobs=0,preview_runtime_loaded=False,
                    palette_survived_restart=True,partial_layers=narrow["layers"],full_layers=broad["layers"],matching_L0_activation=a)

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as temp:
        os.environ["MODEL_SANDBOX_STATE"]=temp
        report=verify()
    Path("evidence/structure-preview.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report)
