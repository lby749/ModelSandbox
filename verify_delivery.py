import hashlib
import json
from pathlib import Path

import httpx

from sandbox.sdk import Client


def main():
    c=Client()
    flow=json.loads(Path("evidence/workflow.json").read_text(encoding="utf8"))
    args=dict(model="tiny",checkpoint=flow["checkpoint"],prompt="山河之间",address=flow["address"],target=flow["compare"]["target"])
    diff=c.wait(c.call("POST","checkpoint-comparisons",args)["job"])
    assert diff["parameter_direction_delta_l2"]>0 and diff["differences"]["logit_gradient"]!=0
    study=flow["research"]
    predictions={p:0. for p in study["spec"]["holdout"]}
    hypothesis=c.call("POST","hypotheses",dict(study=study["study"],text="零激活作为数值比较的空假设。",
             method="manual",author="验收脚本的预设零预测",heldout_predictions=predictions))
    assert len(hypothesis["examples"])==len(predictions)
    job=c.run({"prompt":"河流","steps":1})
    final=c.wait(job)
    live=c.call("GET","live/"+job)
    assert live["cursor"]["step"]==1 and live["final"]["top"]
    panel=c.wait(c.call("POST","components",{"name":"run_summary","parameters":{"run":job}})["job"])
    assert panel["type"]=="metrics"
    direct=c.wait(c.run(dict(prompt="山河",capture={"profile":"full"},rules=[{"address":"L0N3","op":"scale","value":0.5}])))["run"]
    plugin=c.wait(c.run(dict(prompt="山河",capture={"profile":"full"},rules=[{"address":"L0N3","op":"plugin","algorithm":"channel_scale","parameters":{"factor":.5}}])))["run"]
    assert c.call("GET","compare",a=direct,b=plugin,position=2)["total_variation"]==0
    training=c.wait(c.call("POST","training",dict(texts=["山川之中有河流。"],steps=1,address="L0N1",
                             training_rules=[dict(address="L0N1",op="add",value=1)]))["job"])
    metrics=training["metrics"][0]
    assert abs(metrics["activation"]["after"]-metrics["activation"]["before"]-1)<1e-5 and metrics["update_norm"]>0
    state=c.call("GET","scene")
    changed=c.call("PUT","scene",dict(run=flow["base"],position=flow["position"],address=flow["address"],
                    revision=state["revision"],ranges=[[0,1,3],[2,0,2]]))
    assert changed["ranges"]==[[0,1,3],[2,0,2]]
    with httpx.Client(trust_env=False,timeout=30) as h:
        conflict=h.put(c.url+"scene",json={**changed,"revision":state["revision"]})
        assert conflict.status_code==409
        dest=Path("examples")
        dest.mkdir(exist_ok=True)
        for key in ("base","branch"):
            archive=h.get(c.url+f"runs/{flow[key]}/export");archive.raise_for_status()
            (dest/f"{key}-replay.zip").write_bytes(archive.content)
        schema=h.get(c.url.removesuffix("api/")+"openapi.json").json()
        (dest/"openapi.json").write_text(json.dumps(schema,ensure_ascii=False,indent=2),encoding="utf8")
    c.call("PUT","scene",dict(run=flow["base"],address=flow["address"],position=flow["position"],revision=changed["revision"]))
    report=dict(mechanism=diff,hypothesis=hypothesis,training_with_intervention=training,live_cursor=live["cursor"],plugin_panel=panel,
                plugin_intervention_matches_builtin=True,
                scene_conflict=409,exported_examples=["base-replay.zip","branch-replay.zip"])
    Path("evidence/delivery.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":main()
