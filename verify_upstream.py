import gc
import json
import uuid
from pathlib import Path

import numpy as np
from sandbox.analysis_plugins import fit,decode_fitted
from sandbox.contracts import Capture,Experiment,Fit,LensQuery,Rule,DoseSearch
from sandbox.engine import arrays,execute,record
from sandbox.models import Runtime
from sandbox.search import optimize


def main():
    def no_op(message):pass
    def run(r,s):
        key=uuid.uuid4().hex
        execute(key,s,r,no_op)
        return key
    r=Runtime("qwen")
    spec=Experiment(model="qwen",prompt="山川与河流。",capture=Capture(layers=[0,23]),
                    rules=[Rule(address="L0N3",op="add",value=1)])
    native=run(r,spec.model_copy(update={"backend":"native"}))
    bridged=run(r,spec)
    x,y=arrays(native),arrays(bridged)
    errors={key:float(np.max(abs(x[key][:]-y[key][:]))) for key in ("pre/0","post/0","residual/0","residual/23","final")}
    assert max(errors.values())<1e-6,errors
    receipt=dict(TransformerLens=dict(run=bridged,reference=native,backend=record(bridged)["backend"],errors=errors))
    del r,x,y
    gc.collect()
    r=Runtime("qwen")
    traced=run(r,spec.model_copy(update={"backend":"nnsight"}))
    errors={key:float(np.max(abs(arrays(native)[key][:]-arrays(traced)[key][:]))) for key in ("pre/0","post/0","residual/0","residual/23","final")}
    assert max(errors.values())<1e-6,errors
    receipt["NNsight"]=dict(run=traced,reference=native,backend=record(traced)["backend"],errors=errors)
    del r
    gc.collect()
    r=Runtime("tiny")
    ids=[run(r,Experiment(prompt=p,capture=Capture(layers=[1]))) for p in ["水从山上流下。","山谷被河流切开。","春天冰面开始融化。","树木沿河生长。"]]
    addr="L1N1"
    edited=run(r,Experiment(prompt="水从山上流下。",capture=Capture(layers=[1]),
               rules=[Rule(op="replace",address=addr,source=ids[1],source_position=1)]))
    assert arrays(edited)["post/1"][-1,1]==arrays(ids[1])["post/1"][1,1]
    receipt["pyvene"]=dict(run=edited,source=ids[1],source_value=float(arrays(ids[1])["post/1"][1,1]))
    for method in ["sae","tuned_lens"]:
        key=uuid.uuid4().hex
        item=fit(key,Fit(method=method,discovery=ids[:2],holdout=ids[2:],layer=1,steps=3),r,no_op)
        receipt[method]=dict(fit=key,metrics=item["metrics"])
        if method=="tuned_lens":
            saved=item["metrics"]["holdout_estimates"][ids[2]]
            check=decode_fitted(uuid.uuid4().hex,LensQuery(run=ids[2],fit=key,position=saved["position"]),r,no_op)
            assert saved["top"]==check["top"]
    receipt["optuna"]=optimize(uuid.uuid4().hex,DoseSearch(address=addr,prompts=["河流","山脉"],holdout=["森林"],target=10,trials=3),r,no_op)
    Path("evidence/upstream-integration.json").write_text(json.dumps(receipt,indent=2,ensure_ascii=False),encoding="utf8")


if __name__=="__main__":main()
