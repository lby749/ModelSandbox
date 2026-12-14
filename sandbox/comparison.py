import json
from contextlib import ExitStack

import numpy as np
import pyarrow.parquet as pq
import torch

from .models import STATE,location,resolve


def mechanism(job,spec,progress,load):
    if not spec.checkpoint.startswith("ck-"):raise ValueError("请选择训练或变换生成的检查点")
    rows=[]
    for key in (spec.model,spec.checkpoint):
        r=load(key)
        if not r.gpt or r.meta["quantization"]:raise ValueError("梯度和参数方向比较已适配非量化 GPT‑2")
        a=resolve(r.meta,spec.address)
        n=a["channel"]
        ids=r.encode(spec.prompt)
        if len(ids)>512 or spec.target>=r.meta["vocab"]:raise ValueError("Token 或目标越界")
        progress("计算 "+key+" 的参数、激活、梯度与消融效应")
        proj=r.projection(a["layer"])
        recorded=[]
        def tap(module,args):
            z=args[0].detach().requires_grad_(True)
            recorded.append(z)
            return (z,)
        with ExitStack() as hooks:
            hooks.callback(proj.register_forward_pre_hook(tap).remove)
            logits=r.forward(ids)[-1].float()
            gradient,=torch.autograd.grad(logits[spec.target],recorded)
            p=logits.softmax(-1)[spec.target].item()
        def zero(module,args):
            z=args[0].clone()
            z[0,-1,n]=0
            return (z,)
        with torch.inference_mode(),ExitStack() as hooks:
            hooks.callback(proj.register_forward_pre_hook(zero).remove)
            p0=r.forward(ids)[-1].float().softmax(-1)[spec.target].item()
        rows.append(dict(snapshot=r.meta["snapshot"],key=key,ids=ids,p=p,ablation_delta=p0-p,
                         activation=recorded[0][0,-1,n].item(),logit_gradient=gradient[0,-1,n].item(),
                         weight=proj.weight[n].detach().float().cpu().numpy().copy()))
    before,after=rows
    if before["ids"]!=after["ids"]:raise ValueError("快照分词不一致")
    lineage=json.loads((location(spec.checkpoint)/"training.json").read_text(encoding="utf8"))
    if before["snapshot"]!=lineage["source_snapshot"]:raise ValueError("仅允许原快照与其直接训练或修改产物比较")
    w0=before.pop("weight");w1=after.pop("weight")
    result=dict(job=job,spec=spec.model_dump(),runs=rows,parameter_direction_delta_l2=float(np.linalg.norm(w1-w0)),
                differences={k:after[k]-before[k] for k in ("p","ablation_delta","activation","logit_gradient")})
    dest=STATE/"evaluations";dest.mkdir(exist_ok=True)
    (dest/(job+".json")).write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
    return result


def explain(job,spec):
    path=STATE/"studies"/spec.study
    if not (path/"study.json").exists():raise ValueError("需要已完成且具有独立留出提示的研究")
    study=json.loads((path/"study.json").read_text(encoding="utf8"))
    rows=pq.read_table(path/"evidence.parquet").to_pylist()
    observed={r["prompt"]:r["activation"] for r in rows if r["split"]=="holdout" and r["kind"]=="ablate"}
    if set(observed)!=set(spec.heldout_predictions):raise ValueError("请为每个预先保留的提示提供激活预测")
    evidence=[dict(prompt=p,predicted=spec.heldout_predictions[p],observed=v,error=spec.heldout_predictions[p]-v) for p,v in observed.items()]
    result=dict(id=job,definition=spec.model_dump(),snapshot=study["snapshot"],address=study["address"],unit="prompt",
                examples=sorted(evidence,key=lambda r:-abs(r["error"])),mae=float(np.mean([abs(r["error"]) for r in evidence])),
                limitation="事后录入预测，盲评须另行预注册。数值误差不证明单一语义。")
    dest=STATE/"explanations";dest.mkdir(exist_ok=True)
    (dest/(job+".json")).write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
    return result
