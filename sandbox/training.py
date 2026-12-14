import json
import os
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.utils import prune
from transformers import AutoModelForCausalLM,BitsAndBytesConfig

from .models import Runtime, STATE, location, resolve
from .engine import apply_rules,rules_for
from .contracts import Experiment


def train(job,spec,progress):
    if spec.model not in ("tiny","tiny-bpe") and not spec.model.startswith("ck-"):
        raise ValueError("训练和模型修改使用独立实验小模型及其检查点")
    if spec.resume and spec.method not in ("continue","scratch","sft","freeze","distill"):
        raise ValueError("当前方法不支持精确恢复")
    r = Runtime(spec.model)
    torch.manual_seed(spec.seed)
    model = r.model
    ids = [r.encode(s) for s in spec.texts]
    if any(len(seq)<2 or len(seq)>min(512,r.meta["context"]) for seq in ids):
        raise ValueError("训练样本须为 2–512 个 Token")
    teacher = None
    if spec.method=="scratch":
        model = AutoModelForCausalLM.from_config(model.config).to(r.device)
    elif spec.method=="distill":
        teacher = Runtime(spec.model).model.requires_grad_(False).eval()
        model = AutoModelForCausalLM.from_config(model.config).to(r.device)
    elif spec.method=="freeze":
        model.requires_grad_(False)
        model.lm_head.requires_grad_(True)
    elif spec.method=="lora":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model,LoraConfig(r=4,lora_alpha=8,target_modules=["c_attn"],task_type="CAUSAL_LM",fan_in_fan_out=True))
    key = "ck-"+job
    path = STATE/"checkpoints"/key
    tmp = path.with_name(key+".partial")
    metrics = []
    trainable = [p for p in model.parameters() if p.requires_grad]
    if spec.training_rules and spec.method in ("prune","nf4","edit"):
        raise ValueError("训练时干预需选用含训练前向的任务")
    for rule in spec.training_rules:
        if rule.phase=="decode" or rule.op in ("tk_z_median_add","residual_median_add"):
            raise ValueError("训练阶段接受 prefill 或 both，校准剂量需先换算为训练快照上的明确数值")
    intervention=rules_for(Experiment(model=spec.model,prompt=spec.texts[0],rules=spec.training_rules),r)
    tracked=resolve(r.meta,spec.address)
    tmp.mkdir(parents=True)
    try:
        if spec.method=="nf4":
            progress("量化 NF4 权重并生成新快照")
            if not torch.cuda.is_available():raise ValueError("NF4 快照需要 CUDA")
            model=AutoModelForCausalLM.from_pretrained(location(spec.model),local_files_only=True,
                quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float32),dtype=torch.float32,device_map={"":r.device if str(r.device).startswith("cuda") else f"cuda:{torch.cuda.current_device()}"})
        elif spec.method in ("edit","prune"):
            a = resolve(r.meta,spec.address)
            proj = r.projection(a["layer"])
            if spec.method=="prune":
                prune.l1_unstructured(proj,name="weight",amount=spec.amount)
                prune.remove(proj,"weight")
            else:
                with torch.no_grad():
                    proj.weight[a["channel"]].mul_(1-spec.amount)
            progress("保存修改后的独立权重快照")
        else:
            optimizer = torch.optim.AdamW(trainable,lr=spec.lr)
            scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer,factor=1,total_iters=0)
            start = 0
            if spec.resume:
                prior = location(spec.resume)
                info = json.loads((prior/"training.json").read_text(encoding="utf8"))
                ignored = {"steps","resume"}
                prior_config=type(spec).model_validate(info["spec"]).model_dump()
                if {k:v for k,v in spec.model_dump().items() if k not in ignored} != {k:v for k,v in prior_config.items() if k not in ignored}:
                    raise ValueError("恢复配置、来源或数据和上次训练不一致")
                model.load_state_dict(Runtime(spec.resume).model.state_dict())
                state = torch.load(prior/"optimizer.pt",map_location="cpu",weights_only=True)
                optimizer.load_state_dict(state["optimizer"])
                scheduler.load_state_dict(state["scheduler"])
                torch.set_rng_state(state["rng"])
                if state["cuda_rng"] is not None:
                    torch.cuda.set_rng_state_all(state["cuda_rng"])
                start = state["step"]
            model.train()
            for step in range(start,start+spec.steps):
                progress(f"优化器步 {step+1}")
                clock=time.perf_counter()
                seq = torch.tensor([ids[step%len(ids)]],device=r.device)
                captured={}
                track_step=(step+1)%spec.capture_every==0
                root=model.get_base_model() if spec.method=="lora" else model
                layers=set(intervention)
                if track_step:layers.add(tracked["layer"])
                with ExitStack() as stack:
                    for layer in layers:
                        def attach(module,args,layer=layer):
                            z=args[0]
                            changed=apply_rules(z,intervention[layer],z.shape[1]) if layer in intervention else z
                            if track_step and layer==tracked["layer"]:
                                captured["before"]=float(z[0,-1,tracked["channel"]].detach())
                                captured["after"]=float(changed[0,-1,tracked["channel"]].detach())
                            return (changed,) if changed is not z else None
                        stack.callback(root.transformer.h[layer].mlp.c_proj.register_forward_pre_hook(attach).remove)
                    logits = model(input_ids=seq,use_cache=False).logits[:,:-1]
                loss = F.cross_entropy(logits.flatten(0,1),seq[:,1:].flatten())
                if teacher is not None:
                    with torch.no_grad():
                        target = teacher(input_ids=seq,use_cache=False).logits[:,:-1].softmax(-1)
                    loss = F.kl_div(logits.log_softmax(-1),target,reduction="sum")/logits.shape[1]
                optimizer.zero_grad()
                loss.backward()
                grad = torch.nn.utils.clip_grad_norm_(trainable,1.)
                previous=[p.detach().clone() for p in trainable] if track_step else []
                optimizer.step()
                scheduler.step()
                update=sum((p.detach()-old).float().square().sum().item() for p,old in zip(trainable,previous))**.5 if track_step else None
                metrics.append(dict(step=step+1,loss=loss.item(),grad_norm_before_clip=grad.item(),lr=optimizer.param_groups[0]["lr"],
                                    update_norm=update,train_sample=step%len(ids),tokens_per_second=(seq.numel()-1)/(time.perf_counter()-clock),
                                    allocated_gpu_bytes=torch.cuda.memory_allocated(r.device) if str(r.device).startswith("cuda") else 0,activation=captured))
            if spec.method=="lora":
                model.save_pretrained(tmp/"adapter")
                model = model.merge_and_unload()
            else:
                torch.save(dict(optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),step=start+spec.steps,
                                rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if str(r.device).startswith("cuda") else None),tmp/"optimizer.pt")
        model.eval().save_pretrained(tmp,safe_serialization=True)
        shutil.copyfile(location(spec.model)/"tokenizer.json",tmp/"tokenizer.json")
        info = dict(checkpoint=key,source_snapshot=r.meta["snapshot"],spec=spec.model_dump(),metrics=metrics,
                    resumable=(tmp/"optimizer.pt").exists(),trainable_parameters=sum(p.numel() for p in trainable))
        (tmp/"training.json").write_text(json.dumps(info,ensure_ascii=False),encoding="utf8")
        os.replace(tmp,path)
        return info
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
