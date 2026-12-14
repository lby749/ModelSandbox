"""Local two-rank Gloo trainer with independent single-process gradient reference."""
import hashlib
import json
import os
import shutil
import sys
import time
import subprocess
from datetime import timedelta
from pathlib import Path

import torch
import numpy as np
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from .contracts import Contract,Field
from .models import Runtime,STATE,location


class DistributedTraining(Contract):
    model:str="tiny"
    texts:list[str]=Field(min_length=2,max_length=32)
    steps:int=Field(default=3,ge=1,le=32)
    lr:float=Field(default=.001,gt=0,le=.05)


def weights(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        h.update(name.encode());h.update(p.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def loss(model,ids):
    x=torch.tensor([ids],dtype=torch.long)
    return model(input_ids=x,labels=x,use_cache=False).loss


def rank_main(rank,folder):
    torch.set_num_threads(2)
    folder=Path(folder);spec=DistributedTraining.model_validate_json((folder/"spec.json").read_text(encoding="utf8"))
    try:
        dist.init_process_group("gloo",init_method=(folder/"rendezvous").as_uri(),rank=rank,world_size=2,timeout=timedelta(seconds=120))
        store=None;gloo_error=None
    except RuntimeError as exc:
        if "unsupported gloo device" not in str(exc):raise
        gloo_error=str(exc)
        store=dist.FileStore(str(folder/"gradients.store"),2)
        store.set_timeout(timedelta(seconds=120))
    def gather(key,value):
        if store is None:
            out=[None,None];dist.all_gather_object(out,value);return out
        store.set(f"{key}/{rank}",json.dumps(value))
        return [json.loads(store.get(f"{key}/{i}")) for i in (0,1)]
    try:
        r=Runtime(spec.model);m=r.model
        if not r.gpt or any(p.is_cuda for p in m.parameters()):raise ValueError("本地 Gloo 验收使用 CPU GPT‑2")
        m.train()
        # Both arms use the same dropout-free deterministic training contract.
        for mod in m.modules():
            if isinstance(mod,torch.nn.Dropout):mod.p=0
        initial=weights(m)
        ddp=DistributedDataParallel(m) if store is None else m
        reference=None
        if rank==0:
            from copy import deepcopy
            reference=deepcopy(m)
            ref_opt=torch.optim.SGD(reference.parameters(),lr=spec.lr)
        opt=torch.optim.SGD(m.parameters(),lr=spec.lr)
        ids=[r.encode(t) for t in spec.texts]
        if any(not 2<=len(x)<=min(512,r.meta["context"]) for x in ids):raise ValueError("训练样本分词后长度应在 2–512 之间")
        metrics=[]
        for step in range(spec.steps):
            ix=(2*step+rank)%len(ids)
            opt.zero_grad();v=loss(ddp,ids[ix]);v.backward()
            if store is not None:
                params=[p for p in m.parameters() if p.grad is not None]
                flat=torch.cat([p.grad.reshape(-1) for p in params])
                if step==0:
                    mapping=folder/"rank-gradients.bin"
                    if rank==0:
                        with mapping.open("wb") as f:f.truncate(flat.numel()*2*4)
                        store.set("mapped","1")
                    store.get("mapped")
                    slots=np.memmap(mapping,mode="r+",dtype=np.float32,shape=(2,flat.numel()))
                slots[rank]=flat.numpy()
                gather(f"ready/{step}",True)
                avg=torch.from_numpy((slots[0]+slots[1])*.5)
                gather(f"read/{step}",True)
                for p,grad in zip(params,avg.split([p.numel() for p in params])):p.grad.copy_(grad.reshape_as(p))
            opt.step()
            losses=gather(f"loss/{step}",float(v.detach()))
            if rank==0:
                ref_opt.zero_grad()
                for k in (0,1):(loss(reference,ids[(2*step+k)%len(ids)])/2).backward()
                ref_opt.step()
                metrics.append({"step":step+1,"rank_losses":losses})
        final=weights(m);hashes=gather("hash",final);pids=gather("pid",os.getpid())
        if store is not None:
            del slots
            gather("unmapped",True)
            if rank==0:mapping.unlink()
        if rank==0:
            err=max((a-b).abs().max().item() for a,b in zip(m.parameters(),reference.parameters()))
            if hashes[0]!=hashes[1] or initial==final or err>1e-5 or len(set(pids))!=2:
                raise ValueError(f"DDP 数值核验失败: {err}, {hashes}")
            ck="ck-"+folder.name
            dest=STATE/"checkpoints"/ck;dest.parent.mkdir(exist_ok=True)
            tmp=folder/"snapshot";m.save_pretrained(tmp)
            shutil.copyfile(location(spec.model)/"tokenizer.json",tmp/"tokenizer.json")
            info=dict(checkpoint=ck,source_snapshot=r.meta["snapshot"],spec=spec.model_dump(),backend="torch.distributed.Gloo" if store is None else "torch.distributed.FileStore + local shared gradient all-reduce",gloo_error=gloo_error,
                      device="cpu",pids=pids,world_size=2,rank_hashes=hashes,initial_hash=initial,
                      single_process_max_parameter_error=err,resumable=False,metrics=metrics,
                      cuda_devices=torch.cuda.device_count(),nccl_available=dist.is_nccl_available())
            (tmp/"training.json").write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf8");os.replace(tmp,dest)
            (folder/"result.json").write_text(json.dumps(info,indent=2,ensure_ascii=False),encoding="utf8")
    finally:
        if dist.is_initialized():dist.destroy_process_group()


def train_ddp(job,spec,progress):
    folder=STATE/"ddp"/job;folder.mkdir(parents=True)
    (folder/"spec.json").write_text(spec.model_dump_json(),encoding="utf8")
    procs=[]
    with (folder/"worker.log").open("w",encoding="utf8") as log:
        try:
            for rank in (0,1):
                procs.append(subprocess.Popen([sys.executable,"-m","sandbox.ddp",str(rank),str(folder)],
                     env={**os.environ,"MODEL_SANDBOX_DEVICE":"cpu","PYTHONUTF8":"1","HF_HUB_OFFLINE":"1","GLOO_SOCKET_IFNAME":"lo"} if os.name!="nt" else
                         {**os.environ,"MODEL_SANDBOX_DEVICE":"cpu","PYTHONUTF8":"1","HF_HUB_OFFLINE":"1"},
                     stdout=log,stderr=subprocess.STDOUT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0)))
            started=time.monotonic()
            while any(p.poll() is None for p in procs):
                if any(p.poll() not in (None,0) for p in procs):break
                if time.monotonic()-started>600:raise TimeoutError("DDP 作业超过十分钟")
                progress("双进程训练 · 两个 CPU rank");time.sleep(.5)
            if any(p.poll()!=0 for p in procs):raise RuntimeError((folder/"worker.log").read_text(encoding="utf8")[-1800:])
        finally:
            for p in procs:
                if p.poll() is None:p.terminate()
            for p in procs:p.wait(timeout=20)
    return json.loads((folder/"result.json").read_text(encoding="utf8"))


if __name__=="__main__":rank_main(int(sys.argv[1]),sys.argv[2])
