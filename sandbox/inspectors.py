import json
from pathlib import Path
from contextlib import ExitStack
from typing import Literal
import torch
from .contracts import Contract,Field,Experiment
from .connections import weight_vector
from .engine import probability_rows,arrays,record,rules_for,apply_rules,residual_control_hook
from .models import STATE,resolve,location,describe
from functools import lru_cache
from safetensors import safe_open
from .jobs import db


class Lookup(Contract):
    run:str
    address:str
    position:int=Field(ge=0)


class Annotation(Lookup):
    position:int|None=Field(ge=0)
    tag:str=Field(min_length=1,max_length=50)
    level:Literal["假设","观察","已验证"]="假设"
    note:str=Field(default="",max_length=1600)
    remove:bool=False
    expected:dict|None=None


def labels(run,address=None):
    m=record(run)
    with db() as c:
        sql="SELECT address,tag,level,note,run,position FROM labels WHERE snapshot=?";args=[m["model"]["snapshot"]]
        if address:
            sql+=" AND address=?";args.append(resolve(m["model"],address)["address"])
        return [dict(x) for x in c.execute(sql+" ORDER BY address,tag",args)]


def annotate(s):
    m=record(s.run);a=resolve(m["model"],s.address);tag=s.tag.strip()
    if not tag:raise ValueError("标签不能为空")
    if s.position is not None and s.position>=len(m["ids"]):raise ValueError("证据 Token 超出记录范围")
    with db() as c:
        if "expected" in s.model_fields_set:
            c.execute("BEGIN IMMEDIATE")
            row=c.execute("SELECT address,tag,level,note,run,position FROM labels WHERE snapshot=? AND address=? AND tag=?",
                          (a["snapshot_id"],a["address"],tag)).fetchone()
            if (dict(row) if row else None)!=s.expected:raise ValueError("这个标签已被其他操作修改，请重新检查")
        if s.remove:c.execute("DELETE FROM labels WHERE snapshot=? AND address=? AND tag=?",(a["snapshot_id"],a["address"],tag))
        else:c.execute("INSERT OR REPLACE INTO labels(snapshot,address,tag,level,note,run,position) VALUES(?,?,?,?,?,?,?)",(a["snapshot_id"],a["address"],tag,s.level,s.note,s.run,s.position))
    return dict(run=s.run,address=a["address"],tag=tag,labels=labels(s.run,a["address"]))


def tensor_info(run,layer,position,start,limit):
    m=record(run)
    if layer not in m["layers"] or not 0<=position<len(m["ids"]):raise ValueError("这条记录未保存所选层或 Token")
    g=arrays(run);out={}
    for field in ("block_input","pre","post","ffn_output","residual","final","route_ids","route_weights"):
        key="final" if field=="final" else f"{field}/{layer}"
        if key not in g:continue
        v=g[key];row=v[position,start:start+limit].tolist()
        import math
        out[field]=dict(shape=list(v.shape),dtype=str(v.dtype),start=start,values=[x if math.isfinite(x) else None for x in row])
    return dict(run=run,layer=layer,position=position,tensors=out,kv_saved=False,backend=m["backend"])


@lru_cache(maxsize=64)
def channel_changes(key,snapshot,layer):
    """Compare parameters owned by each GPT-2 FFN channel with its direct parent."""
    if not key.startswith("ck-"):return None
    lineage=json.loads((location(key)/"training.json").read_text(encoding="utf8"))
    parent=lineage.get("spec",{}).get("model")
    if not parent or describe(parent)["snapshot"]!=lineage.get("source_snapshot"):return None
    if describe(key)["family"]!="gpt2":return None
    prefix=f"transformer.h.{layer}.mlp."
    with safe_open(location(key)/"model.safetensors",framework="pt") as new, safe_open(location(parent)/"model.safetensors",framework="pt") as old:
        out=new.get_tensor(prefix+"c_proj.weight")-old.get_tensor(prefix+"c_proj.weight")
        inp=new.get_tensor(prefix+"c_fc.weight")-old.get_tensor(prefix+"c_fc.weight")
        bias=new.get_tensor(prefix+"c_fc.bias")-old.get_tensor(prefix+"c_fc.bias")
        return (out.float().square().sum(1)+inp.float().square().sum(0)+bias.float().square()).sqrt().tolist()


@torch.inference_mode()
def diagnostic(job,s,r,progress,kind):
    m=record(s.run);a=resolve(m["model"],s.address);layer=a["layer"]
    if r.meta["snapshot"]!=a["snapshot_id"]:raise ValueError("权重快照与运行不一致")
    if kind=="weights":
        w=weight_vector(r,a).detach().float().cpu()
        indices=w.abs().topk(min(8,len(w))).indices.tolist()
        changed=channel_changes(r.meta["key"],r.meta["snapshot"],layer)
        return dict(source=a["address"],projection=a["module_path"],dimension=len(w),finetune_delta=changed[a["channel"]] if changed else None,
                    edges=[dict(kind="projection",source=a["address"],destination=f"L{layer}R{i}",value=w[i].item()) for i in indices])
    if layer not in m["layers"] or s.position>=len(m["ids"]):raise ValueError("请选取已采集的位置")
    spec=Experiment.model_validate(m["spec"])
    if spec.connections or (spec.rules and r.meta.get("expert_width")):raise ValueError("当前 KV 重算未验证连接编辑或专家干预分支，可在原始基线上查看")
    initial=m["prompt_length"];ids=m["ids"][:max(initial,s.position+1)]
    progress("按记录重新前向并读取真实 cache")
    with ExitStack() as stack:
        if spec.residual_control:
            apply_control,_=residual_control_hook(spec.residual_control,r,m["resolved_residual_control"])
            def projected(module,args,out):return apply_control(out)
            stack.callback(r.projection(spec.residual_control.layer).register_forward_hook(projected).remove)
        for i,group in rules_for(spec,r).items():
            def pre(module,args,group=group):return (apply_rules(args[0],group,initial),*args[1:])
            stack.callback(r.projection(i).register_forward_pre_hook(pre).remove)
        out=r.model(input_ids=torch.tensor([ids],device=r.device),use_cache=True)
    measured=out.logits[0,s.position].float().softmax(-1).cpu()
    if m["spec"]["capture"].get("profile")=="minimal":raise ValueError("极简记录不含概率，KV 概率核验请使用轻量或完整记录")
    if m.get("capture_format"):
        row=probability_rows(s.run)[s.position]["final"]
        saved={item["id"]:item["p"] for item in row["top"]}
        if "target" in row:saved[row["target"]]=row["p"]
        diff=max(abs(measured[token].item()-p) for token,p in saved.items())
        scope=f"摘要所存 {len(saved)} 个词"
    else:
        diff=(measured-torch.from_numpy(arrays(s.run)["final"][s.position])).abs().max().item()
        scope="完整词表"
    cache=out.past_key_values
    if cache is None or not hasattr(cache,"layers"):raise ValueError("此后端未返回可检查的分层缓存")
    block=cache.layers[layer];parts={}
    for name in ("keys","values","conv_states","recurrent_states","conv_state","recurrent_state"):
        v=getattr(block,name,None)
        if isinstance(v,torch.Tensor) and v.numel():
            sample=v[...,min(s.position,v.shape[-2]-1),:] if name in ("keys","values") and v.ndim>=3 else v
            parts[name]=dict(shape=list(v.shape),dtype=str(v.dtype),values=sample.flatten()[:16].float().cpu().tolist())
    if not parts:raise ValueError(f"缓存类型 {type(block).__name__} 未提供受支持的张量")
    result=dict(cache_id=job,source_run=s.run,position=s.position,layer=layer,computed_prefix_length=len(ids),
                source="独立重算，use_cache=True",type=type(block).__name__,probability_max_diff=diff,probability_check_scope=scope,tensors=parts)
    directory=STATE/"cache-inspections";directory.mkdir(exist_ok=True)
    (directory/(job+".json")).write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
    return result
