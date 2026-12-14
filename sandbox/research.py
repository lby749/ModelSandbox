import json
from contextlib import ExitStack

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .contracts import Rule
from .engine import apply_rules
from .models import STATE,resolve


def study(job,spec,r,progress):
    if r.meta.get("expert_width"):raise ValueError("此梯度与对照模板针对稠密 FFN。专家消融请通过实验规则和已记录路由运行")
    a=resolve(r.meta,spec.address)
    i,n=a["layer"],a["channel"]
    if spec.target>=r.meta["vocab"]:
        raise ValueError("目标词表 ID 越界")
    rng=np.random.default_rng(spec.seed)
    control=int(rng.integers(0,r.meta["width"]-1))
    if control>=n: control+=1
    proj=r.projection(i)
    rows=[]
    for split,texts in (("discovery",spec.prompts),("holdout",spec.holdout)):
        for text in texts:
            ids=r.encode(text)
            if not 0<len(ids)<=128:raise ValueError("研究样本需为 1–128 Token")
            refs=[]
            def tap(module,args):
                leaf=args[0].detach().requires_grad_(True)
                refs.append(leaf)
                return (leaf,)
            with ExitStack() as hooks:
                hooks.callback(proj.register_forward_pre_hook(tap).remove)
                logits=r.forward(ids)[-1].float()
                base=logits.softmax(-1)[spec.target].item()
                grad,=torch.autograd.grad(logits[spec.target],refs)
                activation=refs[0][0,-1,n].item()
                attribution=(refs[0][0,-1,n]*grad[0,-1,n]).item()
                control_activation=refs[0][0,-1,control].item()
                control_attribution=(refs[0][0,-1,control]*grad[0,-1,control]).item()
            def measure(operations):
                def intervene(module,args):
                    return (apply_rules(args[0],operations,len(ids)),)
                with torch.inference_mode(),ExitStack() as hooks:
                    hooks.callback(proj.register_forward_pre_hook(intervene).remove)
                    return r.forward(ids)[-1].float().softmax(-1)[spec.target].item()
            for dose in spec.doses:
                for channel,kind in ((n,"target"),(control,"matched_random")):
                    progress(f"{split} · 剂量 {dose:g} · {kind}")
                    rule=Rule(address=f"L{i}N{channel}",op="add",value=dose)
                    p=measure([(rule,channel,None)])
                    rows.append(dict(split=split,prompt=text,position=len(ids)-1,kind=kind,channel=channel,
                                     dose=dose,p=p,baseline=base,delta=p-base,
                                     activation=activation if channel==n else control_activation,
                                     grad_x_activation=attribution if channel==n else control_attribution))
            zero=Rule(address=spec.address,op="zero")
            restore=Rule(address=spec.address,op="replace",source="same forward value")
            for kind,operations in (("ablate",[(zero,n,None)]),("restore",[(zero,n,None),(restore,n,activation)])):
                p=measure(operations)
                rows.append(dict(split=split,prompt=text,position=len(ids)-1,kind=kind,channel=n,dose=None,p=p,
                    baseline=base,delta=p-base,activation=activation,grad_x_activation=attribution))
    stats=[]
    for split in ("discovery","holdout"):
        for dose in spec.doses:
            values=np.array([x["delta"] for x in rows if x["split"]==split and x["kind"]=="target" and x["dose"]==dose])
            if not len(values):continue
            ci=None if len(values)<2 else np.quantile(rng.choice(values,size=(2000,len(values)),replace=True).mean(1),[.025,.975]).tolist()
            controls=[x["delta"] for x in rows if x["split"]==split and x["kind"]=="matched_random" and x["dose"]==dose]
            stats.append(dict(split=split,dose=dose,n=len(values),unit="prompt",mean_delta=float(values.mean()),
                              control_mean_delta=float(np.mean(controls)),bootstrap95=ci))
    dest=STATE/"studies"/job
    dest.mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(rows),dest/"evidence.parquet")
    examples=[{k:x[k] for k in ("prompt","split","activation","position","grad_x_activation","delta")} for x in rows if x["kind"]=="ablate"]
    ordered=sorted(examples,key=lambda x:x["activation"])
    result=dict(study=job,evidence_version=2,snapshot=r.meta["snapshot"],spec=spec.model_dump(),address=a,control=control,stats=stats,
                profile=dict(low=ordered[:3],high=ordered[-3:][::-1],negative=[x for x in ordered if x["activation"]<0][:3],
                             near_zero=sorted(examples,key=lambda x:abs(x["activation"]))[:3],sample_unit="提示末位置"),
                provenance="target-token logit gradient × activation; probability changes from paired real forwards",
                rows=len(rows),file=str(dest/"evidence.parquet"))
    (dest/"study.json").write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
    return result
