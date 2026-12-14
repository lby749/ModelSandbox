import json
from pathlib import Path

import numpy as np
import pluggy
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file
from safetensors.torch import load_file

from .engine import arrays,exact_full_capture,record,summary
from .models import STATE

hookspec=pluggy.HookspecMarker("model_sandbox")
hookimpl=pluggy.HookimplMarker("model_sandbox")


class Methods:
    @hookspec
    def analyzers(self):
        """Return trusted algorithm name -> (manifest, calculation)."""


class Builtins:
    @hookimpl
    def analyzers(self):
        return {name:({"algorithm":name,"version":"1","requires":"captured residuals","protocol":"1",
                       "scope":"one snapshot and layer","backend":"PyTorch","input_schema":"Fit"},func)
                for name,func in (("probe",probe),("sae",sae),("tuned_lens",lens))}


def registry():
    manager=pluggy.PluginManager("model_sandbox")
    manager.add_hookspecs(Methods)
    manager.register(Builtins())
    manager.load_setuptools_entrypoints("model_sandbox.analyzers")
    methods={}
    for group in manager.hook.analyzers():
        if set(group)&set(methods):raise ValueError("重复的分析器名称")
        methods.update(group)
    return methods


def probe(spec,r,train,test,progress):
    def matrix(rows):
        x=torch.stack([a[-1] for _,a in rows])
        ys=[spec.labels.get(m["run"]) for m,_ in rows]
        if any(v not in (0,1) for v in ys):raise ValueError("每个提示需要 0 或 1 的类别标签")
        return x,torch.tensor(ys).float()
    x,y=matrix(train)
    u,v=matrix(test)
    if len(y.unique())!=2:raise ValueError("探针训练集需要两个类别")
    head=nn.Linear(x.shape[-1],1)
    opt=torch.optim.AdamW(head.parameters(),lr=.01)
    for step in range(spec.steps):
        progress(f"线性探针 {step+1}/{spec.steps}")
        loss=F.binary_cross_entropy_with_logits(head(x).flatten(),y)
        opt.zero_grad();loss.backward();opt.step()
    prob=head(u).detach().flatten().sigmoid()
    return head,dict(method="binary logistic probe / prompt-final residual",probability=prob.tolist(),
                     holdout_accuracy=float(((prob>=.5)==v.bool()).float().mean()),labels=v.tolist())


def sae(spec,r,train,test,progress):
    from sae_lens.saes.standard_sae import StandardTrainingSAE,StandardTrainingSAEConfig
    from sae_lens.saes.sae import TrainStepInput
    x=torch.cat([a for _,a in train])
    y=torch.cat([a for _,a in test])
    net=StandardTrainingSAE(StandardTrainingSAEConfig(d_in=x.shape[-1],d_sae=spec.features,l1_coefficient=.01))
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    for step in range(spec.steps):
        progress(f"稀疏自编码器 {step+1}/{spec.steps}")
        forward=net.training_forward_pass(TrainStepInput(sae_in=x,coefficients={"l1":.01},dead_neuron_mask=None,
                                                        n_training_steps=step,is_logging_step=False))
        loss=forward.loss
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        codes=net.encode(y)
        return net,dict(method="SAELens StandardTrainingSAE; L1 coefficient .01",upstream="sae_lens.StandardTrainingSAE",config=net.cfg.to_dict(),address_namespace="SAE:fit_id:F<index>",
                        holdout_mse=F.mse_loss(net.decode(codes),y).item(),active_features=float((codes!=0).float().sum(-1).mean()),
                        features=spec.features,examples=codes[:8].tolist())


def lens(spec,r,train,test,progress):
    dim=train[0][1].shape[-1]
    if dim>1024:raise ValueError("本地 Lens 拟合限制为残差宽度 ≤1024")
    trained=r.fitted_lens()
    translator=trained[0]
    optimizer=torch.optim.AdamW(translator.parameters(),lr=.001)
    # Train the affine translator only. Final norm and output head belong to the frozen snapshot.
    for step in range(spec.steps):
        progress(f"逐层仿射解码器 {step+1}/{spec.steps}")
        m,a=train[step%len(train)]
        pos=(step//len(train))%len(a)
        h=a[pos].to(r.device)
        p=torch.from_numpy(arrays(m["run"])["final"][pos]).to(r.device)
        guess=trained(h.to(translator.weight.dtype),0)
        loss=F.kl_div(guess.log_softmax(-1),p,reduction="sum")
        optimizer.zero_grad()
        gradients=torch.autograd.grad(loss,tuple(translator.parameters()))
        for param,grad in zip(translator.parameters(),gradients):param.grad=grad
        optimizer.step()
    estimates={}
    with torch.no_grad():
        for m,a in test:
            h=a[-1].to(r.device)
            guess=trained(h.to(translator.weight.dtype),0).softmax(-1)
            estimates[m["run"]]=dict(position=len(a)-1,**summary(guess,r,None))
    return translator,dict(method="Tuned Lens / residual plus trained affine translator; full-vocabulary KL teacher",upstream="tuned_lens.TunedLens",
                           teacher_snapshot=r.meta["snapshot"],holdout_estimates=estimates)


def fit(job,spec,r,progress):
    ms=[record(run) for run in spec.discovery+spec.holdout]
    unique={tuple(m["ids"][:m["prompt_length"]]) for m in ms}
    if len(unique)!=len(ms):raise ValueError("发现集与留出集的输入前缀必须互不重复")
    if any(m["model"]["snapshot"]!=r.meta["snapshot"] or spec.layer not in m["layers"] for m in ms):
        raise ValueError("训练和验证必须使用同一模型快照及采集层")
    if sum(m["prompt_length"] for m in ms)>2048:raise ValueError("拟合预算最多 2048 个提示 Token")
    data=[]
    for m in ms:
        if not exact_full_capture(m):raise ValueError("拟合探针、SAE 或 Lens 需要完整 FP32 来源记录")
        group=arrays(m["run"])
        key=f"residual/{spec.layer}"
        if key not in group:raise ValueError("此记录未采集残差，请重新运行")
        data.append((m,torch.from_numpy(group[key][:m["prompt_length"]])))
    idx=len(spec.discovery)
    torch.manual_seed(spec.seed)
    manifest,algorithm=registry()[spec.method]
    artifact,metrics=algorithm(spec,r,data[:idx],data[idx:],progress)
    path=STATE/"fits"/job
    path.mkdir(parents=True)
    save_file({k:v.detach().cpu().contiguous() for k,v in artifact.state_dict().items()},path/"weights.safetensors")
    result=dict(fit=job,snapshot=r.meta["snapshot"],spec=spec.model_dump(),plugin=manifest,metrics=metrics)
    (path/"fit.json").write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
    return result


@torch.no_grad()
def decode_fitted(job,spec,r,progress):
    m=record(spec.run)
    path=STATE/"fits"/spec.fit
    if not (path/"fit.json").exists():raise ValueError("找不到该解码器")
    info=json.loads((path/"fit.json").read_text(encoding="utf8"))
    layer=info["spec"]["layer"]
    if info["spec"]["method"]!="tuned_lens" or info["snapshot"]!=m["model"]["snapshot"] or layer not in m["layers"]:
        raise ValueError("解码器的类型、快照或层不匹配")
    if spec.position>=len(m["ids"]):raise ValueError("Token 越界")
    if not exact_full_capture(record(spec.run)):raise ValueError("拟合的 Lens 解码需要精确的残差，请用完整 FP32 重采")
    group=arrays(spec.run)
    if f"residual/{layer}" not in group:raise ValueError("旧记录未采集残差")
    progress("应用与快照及层匹配的仿射解码器")
    h=torch.from_numpy(group[f"residual/{layer}"][spec.position]).to(r.device)
    weights=load_file(path/"weights.safetensors",device=r.device)
    trained=r.fitted_lens()
    trained[0].load_state_dict(weights)
    out=trained(h.to(trained[0].weight.dtype),0).softmax(-1)
    return dict(run=spec.run,fit=spec.fit,method="Tuned Lens",layer=layer,position=spec.position,**summary(out,r,None))
