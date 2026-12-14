import gzip
import hashlib
import json
import re
import time
from functools import lru_cache
from importlib.util import find_spec
from collections import defaultdict
from contextlib import ExitStack

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import zarr

from .models import STATE, resolve
from .moe import ExpertInputs
from .ranked_capture import RankedCapture,ranked_arrays
from .full_capture import FullWriter,full_arrays
from .compact_capture import compact_arrays


def run_dir(run):
    if not re.fullmatch(r"[a-f0-9]{32}",run):
        raise ValueError("运行编号格式错误")
    return STATE / "runs" / run


def record(run):
    path = run_dir(run) / "manifest.json"
    if not path.is_file():
        raise ValueError("未找到完整运行记录")
    manifest=json.loads(path.read_text(encoding="utf8"))
    # A missing profile identifies a record created by the original full-tensor writer.
    manifest["spec"]["capture"].setdefault("profile","full")
    return manifest


@lru_cache(maxsize=4)
def probability_rows(run):
    packed=run_dir(run)/"probabilities.json.gz"
    if packed.is_file():
        with gzip.open(packed,"rt",encoding="utf8") as f:return json.load(f)
    return json.loads((run_dir(run)/"probabilities.json").read_text(encoding="utf8"))


def exact_full_capture(manifest):
    storage=manifest.get("full_storage",{})
    return not manifest.get("capture_format") and storage.get("activations_exact",storage.get("precision","fp32")=="fp32")


def arrays(run):
    ranked=run_dir(run)/"ranked.npz"
    if ranked.is_file():return ranked_arrays(ranked)
    path=run_dir(run)/"activations.npz"
    if path.is_file():return compact_arrays(path)
    if (run_dir(run)/"full.index.json.gz").is_file():return full_arrays(run_dir(run))
    return zarr.open_group(str(run_dir(run) / "tensors.zarr"), mode="r")


def distribution(logits, spec):
    filtered = logits.float() / spec.temperature
    if spec.top_k and spec.top_k < filtered.shape[-1]:
        cutoff = filtered.topk(spec.top_k).values[..., -1:]
        filtered = filtered.masked_fill(filtered < cutoff, -torch.inf)
    if spec.top_p < 1:
        ordered, indices = filtered.sort(descending=True)
        probs = ordered.softmax(-1)
        ordered = ordered.masked_fill(probs.cumsum(-1)-probs >= spec.top_p,-torch.inf)
        filtered = torch.empty_like(filtered).scatter_(-1,indices,ordered)
    return filtered.softmax(-1)


def summary(probs, runtime, target):
    values, indices = probs.topk(min(8,len(probs)))
    result = dict(top=[dict(id=i,text=runtime.token(i),p=v) for i,v in zip(indices.tolist(),values.tolist())],
                  other=max(0.,1.-values.sum().item()), entropy=-(probs*probs.clamp_min(1e-38).log()).sum().item())
    if target is not None:
        result.update(target=target,p=probs[target].item(),rank=1+int((probs>probs[target]).sum()))
    return result


def layer_summaries(hidden,runtime,target):
    """Bound full-vocabulary intermediates, batch projection, copy only summaries to host."""
    vocab=runtime.meta["vocab"]
    # At most 32 MiB across logits, probabilities and entropy temporaries.
    batch=max(1,min(64,32*1024**2//(vocab*16)))
    for states in hidden.split(batch):
        # GPT-2's constructed weights amplify GEMM/GEMV rounding in entropy.
        # BF16 has a similar rounding constraint. Batch reductions for both,
        # retaining the reference projection; use GEMM on the validated Qwen FP32 path.
        batched_head=hidden.dtype==torch.float32 and runtime.meta["family"]=="qwen2"
        logits=(runtime.lens(states) if batched_head else
                torch.stack([runtime.lens(state[None,None])[0,0] for state in states]))
        probs=logits.softmax(-1)
        values,indices=probs.topk(min(8,vocab),dim=-1)
        rest=(1-values.sum(-1)).clamp_min(0).tolist()
        entropies=(-(probs*probs.clamp_min(1e-38).log()).sum(-1)).tolist()
        if target is not None:
            targets=probs[:,target]
            target_values=targets.tolist()
            ranks=((probs>targets[:,None]).sum(-1)+1).tolist()
        for j,(ids,ps) in enumerate(zip(indices.tolist(),values.tolist())):
            row=dict(top=[dict(id=i,text=runtime.token(i),p=p) for i,p in zip(ids,ps)],other=rest[j],entropy=entropies[j])
            if target is not None:row.update(target=target,p=target_values[j],rank=ranks[j])
            yield row


def positions(rule, initial, total):
    # Full-prefix recomputation replays the intervention at its original positions.
    prefill = list(range(initial)) if rule.phase != "decode" else []
    if rule.position == "last":
        prefill = prefill[-1:]
    decode = list(range(initial,total)) if rule.phase != "prefill" else []
    selected = prefill + decode
    return [rule.position] if isinstance(rule.position,int) and rule.position in selected else (
        [] if isinstance(rule.position,int) else selected)


def calibration_median(runtime, source_id, layer, residual):
    source = record(source_id)
    original = source["spec"]
    if (source["model"]["snapshot"] != runtime.meta["snapshot"] or original["rules"]
            or original.get("connections") or original.get("residual_control") or runtime.meta.get("expert_width")):
        raise ValueError("剂量校准需要同一稠密模型的无干预基线")
    if not exact_full_capture(source):
        raise ValueError("剂量校准需要完整且精确保存的基线")
    if layer not in source["layers"]:
        raise ValueError("校准层缺失")
    length = source["prompt_length"]
    if residual and length < 3:
        raise ValueError("原残差校准脚本跳过短于三个 Token 的提示")
    group = arrays(source_id)
    key = f"{'residual' if residual else 'pre'}/{layer}"
    if key not in group:
        raise ValueError("原运行未捕获此校准张量")
    sample = torch.from_numpy(group[key][int(length > 1):length]).to(runtime.device)
    if not torch.isfinite(sample).all():
        raise ValueError("校准所需张量不完整")
    if residual and layer == runtime.meta["layers"] - 1:
        # The final hidden_states element in these text models is normalized.
        sample = runtime.norm(sample.to(dtype=runtime.model.lm_head.weight.dtype))
    norms = sample.float().norm(dim=-1)
    return float(np.median(norms.cpu().numpy())) if residual else norms.median().item()


def validate_residual_control(spec, meta):
    control = spec.residual_control
    if control is None:
        return
    if meta.get("expert_width") or spec.backend not in ("auto", "native"):
        raise ValueError("随机残差对照需要原生稠密 FFN 后端")
    if control.layer >= meta["layers"] or (spec.capture.layers is not None and control.layer not in spec.capture.layers):
        raise ValueError("随机方向的目标层必须存在并纳入采集")


def residual_control_hook(control, runtime, replay=None):
    median = (replay["median_residual_norm"] if replay is not None else
              calibration_median(runtime, control.source, control.layer, residual=True))
    width = runtime.model.config.get_text_config().hidden_size
    rng = torch.Generator(device="cpu").manual_seed(control.seed)
    unit = torch.randn((1, width), generator=rng, dtype=torch.float32, device="cpu")
    unit = unit / unit.norm()
    magnitude = abs(control.dose) * median
    write = unit.to(runtime.device) * magnitude
    if not torch.isfinite(write).all():
        raise ValueError("随机方向写入量超出可表示范围")
    receipt = dict(layer=control.layer, seed=control.seed, source=control.source, dose=control.dose,
                   width=width, stage="ffn_down_projection_output", position="all", phase="both",
                   median_residual_norm=median, target_norm=magnitude, forwards=0,
                   direction_sha256=hashlib.sha256(unit.numpy().astype("<f4",copy=False).tobytes()).hexdigest())
    if replay is not None and receipt["direction_sha256"] != replay["direction_sha256"]:
        raise ValueError("重算方向与原记录的 SHA256 不一致")

    def apply(output):
        delta = write.to(dtype=output.dtype)
        if not receipt["forwards"]:
            if replay is not None and (replay["dtype"] != str(output.dtype) or replay["device"] != str(output.device)):
                raise ValueError("随机对照重算的设备或精度与原记录不同")
            if not torch.isfinite(delta).all():
                raise ValueError("随机方向在当前模型精度下溢出")
        changed = output + delta if magnitude else output
        if not torch.isfinite(changed).all():
            raise ValueError("随机方向写入后得到非有限激活")
        if not receipt["forwards"]:
            receipt.update(device=str(output.device), dtype=str(output.dtype),
                           cast_write_norm=delta.float().norm().item(),
                           first_position_change_norm=(changed[0,0].float()-output[0,0].float()).norm().item())
        receipt["forwards"] += 1
        return changed
    return apply, receipt


def rules_for(spec, runtime):
    meta=runtime.meta
    groups = defaultdict(list)
    for rule in spec.rules:
        a = resolve(meta,rule.address)
        replacement = None
        if rule.op=="plugin":
            from .extensions import component
            component(rule.algorithm,rule.parameters,"intervention")
        if rule.op in ("replace","mean"):
            source = record(rule.source)
            if source["model"]["snapshot"] != meta["snapshot"] or a["layer"] not in source["layers"]:
                raise ValueError("替换来源的快照或采集层不匹配")
            if not exact_full_capture(source) and rule.op=="mean":
                raise ValueError("全序列均值替换需要完整 FP32 来源记录")
            col = arrays(rule.source)[f"post/{a['layer']}"][:,a["flat_channel"]][:len(source["ids"])]
            if rule.op=="replace" and rule.source_position>=len(col):
                raise ValueError("来源 Token 越界")
            cap=source["spec"]["capture"]
            if rule.op=="mean" and (cap.get("positions") is not None or cap.get("every",1)!=1 or cap.get("statistics_only")):
                raise ValueError("全序列均值替换需要所有位置的精确来源记录")
            replacement = float(np.nanmean(col) if rule.op=="mean" else col[rule.source_position])
            if not np.isfinite(replacement): raise ValueError("来源专家在所选位置未执行")
        if rule.op in ("tk_z_median_add","residual_median_add"):
            i,n=a["layer"],a["channel"]
            median=calibration_median(runtime,rule.source,i,residual=rule.op=="residual_median_add")
            w=runtime.projection(i).weight
            norm=(w[n] if runtime.gpt else w[:,n]).float().norm().item()
            if norm==0:raise ValueError("输出方向范数为零")
            replacement=rule.value*median/norm
        groups[a["layer"]].append((rule,a["flat_channel"],replacement))
    return groups


def apply_rules(z, group, initial):
    changed = z.clone()
    for rule,n,reference in group:
        ix = positions(rule,initial,z.shape[1])
        v = changed[:,ix,n]
        if rule.op=="zero": v = torch.zeros_like(v)
        elif rule.op=="add": v = v + rule.value
        elif rule.op=="scale": v = v * rule.value
        elif rule.op=="tk_z_median_add":v=v+reference
        elif rule.op=="residual_median_add":
            # The original writes delta into a zeros_like tensor *before* addition.
            v=v+v.new_tensor(reference)
        elif rule.op=="clamp": v = v.clamp(rule.value,rule.upper)
        elif rule.op=="plugin":
            from .extensions import catalog
            v=catalog()[rule.algorithm]["handler"](v,rule.parameters)
        elif rule.op in ("replace","mean"):
            from vendor.pyvene_core.intervention_utils import _do_intervention_by_swap
            # The address and phase mask already selected one channel. Invoke the upstream
            # kernel on that subspace without constructing a torch module for each step.
            selected=v.unsqueeze(-1)
            source=v.new_tensor(reference).expand_as(selected)
            v=_do_intervention_by_swap(selected,source,mode="interchange",interchange_dim=1).squeeze(-1)
        else:raise ValueError("未注册的干预算子")
        changed[:,ix,n] = v
    return changed


@torch.inference_mode()
def execute(run, spec, r, progress):
    start = time.perf_counter()
    ids = list(spec.input_ids) if spec.input_ids is not None else r.encode(spec.prompt)
    if not ids or min(ids)<0 or max(ids)>=r.meta["vocab"]:raise ValueError("Token ID 超出快照词表")
    initial = spec.input_prompt_length or len(ids)
    if spec.input_prompt_length is not None and (spec.input_ids is None or initial>len(ids)):raise ValueError("固定序列的提示边界超出输入")
    length = len(ids) + spec.steps
    meta = r.meta
    validate_residual_control(spec,meta)
    control = spec.residual_control
    apply_control, control_receipt = residual_control_hook(control,r) if control else (None,None)
    from .connections import ConnectionPlan
    links=ConnectionPlan(r,spec)
    if links.edges and spec.backend not in ("auto","native"):raise ValueError("连接编辑请使用 auto 或 native")
    if any(e.position!="all" and not 0<=e.position<length for e in spec.connections):raise ValueError("连接生效位置越界")
    bridge=spec.backend=="transformerlens" or (not control and not links.edges and spec.backend=="auto"
            and meta["family"]=="qwen2" and find_spec("transformer_lens") is not None)
    if bridge and find_spec("transformer_lens") is None:raise ValueError("当前环境没有安装 TransformerLens，请使用 native 或 auto")
    nnsight=spec.backend=="nnsight"
    if nnsight and meta["family"]!="qwen2":raise ValueError("当前 NNsight 运行器已验证 Qwen2")
    if bridge and meta["family"]!="qwen2":raise ValueError("当前 TransformerLens 运行器已验证 Qwen2；其他家族选择 native 或 auto")
    if initial < 1 or length > min(512,meta["context"]):
        raise ValueError("输入及生成长度须在 1–512 Token 且不超过模型上下文")
    if spec.target is not None and spec.target >= meta["vocab"]:
        raise ValueError("目标 Token ID 越界")
    layers = list(range(meta["layers"])) if spec.capture.layers is None else sorted(set(spec.capture.layers))
    if not layers or min(layers)<0 or max(layers)>=meta["layers"]:
        raise ValueError("采集层范围无效")
    groups = rules_for(spec,r)
    channels=sorted(set(spec.capture.channels)) if spec.capture.channels else None
    if channels and (channels[0]<0 or channels[-1]>=meta["width"]):raise ValueError("采集通道越界")
    positions_to_save=set(spec.capture.positions if spec.capture.positions is not None else range(length))
    if not positions_to_save or min(positions_to_save)<0 or max(positions_to_save)>=length:raise ValueError("采集位置越界")
    positions_to_save={p for p in positions_to_save if p%spec.capture.every==0}
    if not positions_to_save:raise ValueError("所选位置与抽样间隔没有交集")
    if (set(groups)|links.layers)-set(layers):
        raise ValueError("须记录每个干预层")
    for rule in spec.rules:
        if isinstance(rule.position,int) and not positions(rule,initial,length):
            raise ValueError("干预 Token 超出所选阶段")
    hidden=r.model.config.get_text_config().hidden_size
    ncols=0 if spec.capture.statistics_only else (len(channels) if channels else meta["width"])
    native=not bridge and not nnsight
    estimated = (len(positions_to_save)*len(layers)*ncols*2+length*(len(layers)*hidden*(3 if native else 1)+meta["vocab"]))*4
    fp32_estimated=estimated
    if spec.capture.profile=="full" and spec.capture.precision!="fp32":
        # Worst-case packed tensor payload including block scales and optional nonfinite tags.
        def row_bytes(width):
            bits={"fp4":4,"int8":8,"fp16":16,"bf16":16}[spec.capture.precision]
            if spec.capture.precision=="bf16":return width*2
            return (width*bits+7)//8+4*((width+31)//32)+(width+3)//4
        estimated=(len(positions_to_save)*len(layers)*2*row_bytes(ncols)+
                   length*(len(layers)*(3 if native else 1)*row_bytes(hidden)+4*meta["vocab"]))
        if meta.get("expert_width"):estimated+=length*len(layers)*8*r.model.config.num_experts_per_tok
    compact=spec.capture.profile!="full"
    minimal=spec.capture.profile=="minimal"
    buffer=None
    if compact:
        buffer=RankedCapture(spec,r,layers,positions_to_save,length,links,lambda rule:positions(rule,initial,length))
    if not compact and estimated > spec.capture.max_mib*2**20:
        raise ValueError(f"采集约需 {estimated/2**20:.1f} MiB，超出指定预算")
    parent = record(spec.parent) if spec.parent else None
    if parent and (parent["model"]["snapshot"] != meta["snapshot"] or ids[:initial] != parent["ids"][:parent["prompt_length"]]):
        raise ValueError("干预分支必须使用基线的模型快照与输入前缀")
    folder = run_dir(run)
    folder.mkdir(parents=True,exist_ok=False)
    z = None if compact else FullWriter(folder,spec.capture.precision,channels)
    outputs = {}
    for layer in ([] if compact else layers):
        if native:
            for field in ("block_input","ffn_output"):
                outputs[layer,field]=z.create_array(f"{field}/{layer}",shape=(length,hidden),chunks=(min(length,16),hidden),dtype="float32")
        if meta.get("expert_width"):
            top=r.model.config.num_experts_per_tok
            for field,dt in (("route_ids","int32"),("route_weights","float32")):
                outputs[layer,field]=z.create_array(f"{field}/{layer}",shape=(length,top),chunks=(min(length,32),top),dtype=dt)
        outputs[layer,"residual"]=z.create_array(f"residual/{layer}",shape=(length,hidden),chunks=(min(length,16),hidden),dtype="float32")
        for stage in ("pre","post"):
            outputs[layer,stage] = z.create_array(f"{stage}/{layer}",shape=(length,meta["width"]),chunks=(min(length,16),min(meta["width"],256) if channels else meta["width"]),dtype="float32",fill_value=np.nan)
    stats=[]
    def write_slice(layer,stage,data,offset):
        nonlocal scale
        a=data.float().cpu().numpy()
        selected=[p for p in range(offset,offset+len(a)) if p in positions_to_save]
        if not selected:return
        local=[p-offset for p in selected]
        sample=a[local] if channels is None else a[np.ix_(local,channels)]
        if stage=="pre" and np.isfinite(sample).any():
            scale=max(scale,float(np.abs(sample[np.isfinite(sample)]).max()))
        if not spec.capture.statistics_only:
            if channels is None and len(selected)==len(a):
                outputs[layer,stage][offset:offset+len(a)]=a
            else:
                outputs[layer,stage].oindex[selected,slice(None) if channels is None else channels]=sample
        for p,row in zip(selected,sample):
            v=row[np.isfinite(row)]
            stats.append(dict(layer=layer,stage=stage,position=p,count=len(v),mean=float(v.mean()) if len(v) else None,
                              minimum=float(v.min()) if len(v) else None,maximum=float(v.max()) if len(v) else None))
    raw = None if compact else z.create_array("final",shape=(length,meta["vocab"]),chunks=(1,min(meta["vocab"],32768)),dtype="float32")
    events, rows = [], []
    scale = 0.
    generator = torch.Generator(device="cpu").manual_seed(spec.seed)
    for step in range(spec.steps+1):
        links.begin(len(ids))
        first_event=len(events)
        offset = 0 if step==0 else len(ids)-1
        part = slice(offset,len(ids))
        lens = {}
        def observe_projection(layer):
            def hook(module,args):
                original = args[0]
                changed = apply_rules(original,groups[layer],initial) if layer in groups else original
                if links.edges:changed=links.channels(layer,changed)
                if compact:
                    buffer.observe(layer,range(offset,len(ids)),original[0,part],changed[0,part])
                else:
                    for stage,tensor in (("pre",original),("post",changed)):write_slice(layer,stage,tensor[0,part],offset)
                return (changed,*args[1:]) if changed is not original else None
            return hook
        def observe_block(layer):
            def hook(module,args,out):
                hidden = out[0] if isinstance(out,tuple) else out
                progress(f"筛选全模型关键通道 · 生成步 {step}" if minimal else f"记录第 {layer} 层，生成步 {step}")
                if minimal:return
                if compact:
                    events.append(dict(seq=len(events),step=step,position=len(ids)-1,layer=layer,stage=meta["stage"],
                                       phase="decode" if len(ids)-1>=initial else "prefill",recorded_seconds=time.perf_counter()-start))
                    return
                outputs[layer,"residual"][part]=hidden[0,part].float().cpu().numpy()
                for pos,decoded in enumerate(layer_summaries(hidden[0,part],r,spec.target),start=offset):
                    lens[layer,pos] = decoded
                    events.append(dict(seq=len(events),step=step,position=pos,layer=layer,
                                       stage=meta["stage"],phase="decode" if pos>=initial else "prefill",
                                       recorded_seconds=time.perf_counter()-start))
            return hook
        with ExitStack() as stack:
            for layer in ([] if bridge or nnsight else layers):
                def block_input(module,args,kwargs,layer=layer):
                    v=args[0] if args else kwargs["hidden_states"]
                    outputs[layer,"block_input"][part]=v[0,part].float().cpu().numpy()
                if not compact:stack.callback(r.blocks[layer].register_forward_pre_hook(block_input,with_kwargs=True).remove)
                if meta.get("expert_width"):
                    def change(e,idx,z,total,layer=layer):
                        width=meta["expert_width"]
                        scope=[(rule,n%width,ref) for rule,n,ref in groups[layer] if n//width==e]
                        if scope:
                            full=z.new_zeros(1,total,width)
                            full[0,idx]=z
                            z=apply_rules(full,scope,initial)[0,idx]
                        return links.channels(layer,z.unsqueeze(0),e,idx)[0] if links.edges else z
                    def expert_observe(e,idx,before,after,gates,layer=layer):
                        keep=idx>=offset
                        if keep.any():buffer.observe(layer,idx[keep].tolist(),before[keep],after[keep],e*meta["expert_width"],gates[keep])
                    mode=ExpertInputs(r,layer,change,observer=expert_observe if compact else None)
                    stack.enter_context(mode)
                    stack.callback(mode.module.register_forward_pre_hook(mode.begin).remove)
                    def end(module,args,out,mode=mode,layer=layer):
                        result=links.projection_output(layer,out,(mode.route,mode.weights))
                        if not compact:outputs[layer,"ffn_output"][part]=result.reshape(1,-1,hidden)[0,part].float().cpu().numpy()
                        for name,value in (("route_ids",mode.route[part].int()),("route_weights",mode.weights[part].float())):
                            if minimal:continue
                            dst=buffer.routes[name][buffer.layers[layer]] if compact else outputs[layer,name]
                            dst[part]=value.cpu().numpy()
                        mode.finish()
                        if not compact:
                            for stage,t in (("pre",mode.pre),("post",mode.post)):write_slice(layer,stage,t[0,part],offset)
                        return result if result is not out else None
                    stack.callback(mode.module.register_forward_hook(end).remove)
                else:
                    stack.callback(r.projection(layer).register_forward_pre_hook(observe_projection(layer)).remove)
                    def projected(module,args,out,layer=layer):
                        result=links.projection_output(layer,out)
                        if control and layer==control.layer:
                            result=apply_control(result)
                        if not compact:outputs[layer,"ffn_output"][part]=result[0,part].float().cpu().numpy()
                        return result if result is not out else None
                    if not compact or links.edges or (control and layer==control.layer):
                        stack.callback(r.projection(layer).register_forward_hook(projected).remove)
                stack.callback(r.blocks[layer].register_forward_hook(observe_block(layer)).remove)
            if bridge:all_logits=r.bridge_forward(ids,layers,observe_projection,observe_block)
            elif nnsight:all_logits=r.nnsight_forward(ids,layers,observe_projection,observe_block)
            else:all_logits=r.forward(ids)
        if minimal:
            if step<spec.steps:sampled=distribution(all_logits[-1].float(),spec)
        else:
            for pos in range(offset,len(ids)):
                logits = all_logits[pos].float()
                probs = logits.softmax(-1)
                sampled = distribution(logits,spec)
                if raw is not None:raw[pos] = probs.cpu().numpy()
                rows.append(dict(position=pos,final=summary(probs,r,spec.target),sampling=summary(sampled,r,spec.target),
                                 lens={} if compact else {str(i):lens[i,pos] for i in layers}))
            step_events=folder/f"step-{step:03d}.parquet"
            pq.write_table(pa.Table.from_pylist(events[first_event:]),step_events.with_suffix(".tmp"))
            step_events.with_suffix(".tmp").replace(step_events)
    
            commit=folder/"cursor.tmp"
            commit.write_text(json.dumps(dict(run=run,step=step,last_seq=len(events)-1,last_position=len(ids)-1,
                                             layers=layers,snapshot=meta["snapshot"],frame={"final":rows[-1]["final"],"sampling":rows[-1]["sampling"]})),encoding="utf8")
            commit.replace(folder/"cursor.json")
        if step<spec.steps:
            token = torch.multinomial(sampled.cpu(),1,generator=generator).item()
            eos=r.model.generation_config.eos_token_id
            if token in (eos if isinstance(eos,list) else [eos]):
                break
            ids.append(token)
    if stats:pq.write_table(pa.Table.from_pylist(stats),folder/"activation_statistics.parquet")
    if not minimal:pq.write_table(pa.Table.from_pylist(events),folder / "events.parquet")
    if compact:
        ranking=buffer.finish(folder/"ranked.npz",len(ids));scale=buffer.scale
        if buffer.stats:pq.write_table(pa.Table.from_pylist(buffer.stats),folder/"activation_statistics.parquet")
    else:z.finish(len(ids))
    if not minimal:
        with gzip.open(folder/"probabilities.json.gz","wt",encoding="utf8") as f:json.dump(rows,f,ensure_ascii=False,separators=(",",":"))
    manifest = dict(version=4 if compact else 3,run=run,model=meta,spec=spec.model_dump(),device=r.device,
                    backend=("TransformerLens TransformerBridge" if bridge else "NNsight.trace" if nnsight else "transformers/eager")+"; full-prefix recompute", layers=layers,ids=ids,
                    tokens=[r.token(i) for i in ids],prompt_length=initial,
                    generated_text=r.tokenizer.decode(ids[initial:],skip_special_tokens=True),
                    scale=parent["scale"] if parent else max(scale,1e-10),
                    resolved_connections=links.manifest(),
                    **({"resolved_residual_control":control_receipt} if control else {}),
                    resolved_rules=[{"layer":i,"channel":n,"op":rule.op,"resolved_value":v} for i,items in groups.items() for rule,n,v in items],
                    lens_execution="bounded summaries; Qwen2 FP32 batched head; other families retain native one-position head",
                    seconds=time.perf_counter()-start,events=len(events),estimated_bytes=estimated)
    if compact:
        manifest["capture_format"]=ranking
        manifest["lens_execution"]="not retained in ranked capture"
        manifest["full_estimated_bytes"]=manifest.pop("estimated_bytes")
        manifest["estimated_bytes"]=ranking["observations"]*{"fp4":1,"int8":2,"fp16":4,"bf16":4,"fp32":8}[spec.capture.precision]
    else:
        manifest["fp32_tensor_estimate"]=fp32_estimated
        manifest["full_storage"]=dict(profile="full",precision=spec.capture.precision,version=1,probabilities="lossless FP32, full vocabulary",
                                      routing="lossless",codec="bitshuffle+zstd, adaptive dictionaries and chunk deduplication",
                                      activations_exact=all(block[0] not in ("fp4","int8","fp16","bf16") for block in z.blocks),
                                      quantization={"bf16":"native BF16, round-to-nearest-even","fp32":"lossless","fp4":"block32 E2M1 with FP32 peaks","int8":"block32 scaled INT8","fp16":"block32 scaled FP16"}[spec.capture.precision])
    manifest["positions_per_second_including_capture"]=len(ids)/manifest["seconds"]
    tmp = folder / "manifest.tmp"
    other_bytes=sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    manifest["stored_bytes"]=0
    while True:
        encoded=json.dumps(manifest,ensure_ascii=False).encode("utf8")
        if manifest["stored_bytes"]==other_bytes+len(encoded):break
        manifest["stored_bytes"]=other_bytes+len(encoded)
    tmp.write_bytes(encoded)
    tmp.replace(folder / "manifest.json")
    return {"run":run}
