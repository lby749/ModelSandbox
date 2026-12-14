"""Compare the Tk calibration and a single harmless arithmetic intervention against the local source."""
import hashlib
import importlib.util
import json
import sys
import uuid
from pathlib import Path

import numpy as np
import torch

from sandbox.contracts import Capture,Experiment,Rule
from sandbox.engine import arrays,execute,record
from sandbox.models import Runtime


def main():
    path=Path("D:/Desktop/New folder (8)/Qwen35_EvilNeuron/tk/core.py")
    spec=importlib.util.spec_from_file_location("sandbox_comparison_original_core",path)
    source=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=source
    spec.loader.exec_module(source)
    r=Runtime("qwen35-0.8B")
    adapter=source.ModelAdapter.resolve(r.model)
    prompt="山间的河流向东流过平原。"
    layer,n=0,0
    dose=.01
    experiment=Experiment(model=r.meta["key"],prompt=prompt,capture=Capture(profile="full",layers=[0,len(r.blocks)-1]))
    baseline=uuid.uuid4().hex
    execute(baseline,experiment,r,lambda s:None)
    med=source.calibrate_medians(adapter,r.tokenizer,[prompt],device=r.device)[layer]
    original_delta=source.dose_delta(adapter,layer,n,dose,med)
    ids=r.encode(prompt)
    with torch.inference_mode(),source.Steering(adapter,layer,n,original_delta,positions=[len(ids)-1]):
        expected=r.forward(ids)[-1].float().softmax(-1).cpu().numpy()
    branch=uuid.uuid4().hex
    rule=Rule(address=f"L{layer}N{n}",op="tk_z_median_add",value=dose,source=baseline)
    execute(branch,experiment.model_copy(update=dict(parent=baseline,rules=[rule])),r,lambda s:None)
    delta=record(branch)["resolved_rules"][0]["resolved_value"]
    err=float(abs(expected-arrays(branch)["final"][-1]).max())
    assert np.isclose(delta,original_delta,rtol=1e-6) and err<1e-6
    info=dict(passed=True,recipe="tk_z_median_add",source=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              snapshot=r.meta["snapshot"],input=prompt,layer=layer,channel=n,median=med,original_delta=original_delta,
              applied_delta=delta,probability_max_error=err,baseline=baseline,branch=branch,
              sel_identity="原始代码未将该配方命名为 SEL")
    Path("evidence/original-recipe.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    path=path.parents[1]/"src/steer.py"
    loader=importlib.util.spec_from_file_location("sandbox_comparison_steer",path)
    steer=importlib.util.module_from_spec(loader)
    loader.loader.exec_module(steer)
    medians=steer.calibrate_medians(r.model,r.tokenizer,[prompt],device=r.device)
    checks=[]
    for layer in (0,len(r.blocks)-1):
        d=steer.compute_delta(r.model,layer,n,dose,medians[layer])
        with torch.inference_mode(),steer.Steering(r.model,layer,n,d,mode="in"):
            expected=r.forward(ids).float().softmax(-1).cpu().numpy()
        branch=uuid.uuid4().hex
        rule=Rule(address=f"L{layer}N{n}",op="residual_median_add",value=dose,source=baseline,phase="both",position="all")
        execute(branch,experiment.model_copy(update=dict(parent=baseline,rules=[rule])),r,lambda s:None)
        applied=record(branch)["resolved_rules"][0]["resolved_value"]
        err=float(abs(expected-arrays(branch)["final"][:]).max())
        assert np.isclose(applied,d,rtol=1e-5) and err<1e-6,(applied,d,err,layer)
        checks.append(dict(layer=layer,channel=n,median=medians[layer],source_delta=d,applied_delta=applied,all_position_probability_error=err,branch=branch))
    info=dict(recipe="residual_median_add",passed=True,source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              baseline=baseline,checks=checks,prompt=prompt,snapshot=r.meta["snapshot"])
    Path("evidence/residual-recipe.json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")


if __name__=="__main__":main()
