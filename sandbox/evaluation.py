import json
import numpy as np
import torch
from .models import STATE


@torch.inference_mode()
def evaluate(job,spec,progress,load):
    samples=[]
    for name in [spec.model]+([spec.compare_model] if spec.compare_model else []):
        r=load(name)
        scores=[]
        for p,c in zip(spec.prompts,spec.completions):
            progress(f"固定续写评分 {len(scores)+1}/{len(spec.prompts)}")
            prefix=r.encode(p)
            tokens=r.encode(p+c)
            if tokens[:len(prefix)]!=prefix or len(tokens)<=len(prefix) or len(tokens)>512 or not prefix:
                raise ValueError("拼接后前缀分词必须一致且续写非空，总长度不超过 512")
            logits=r.forward(tokens) [len(prefix)-1:-1].float()
            targets=torch.tensor(tokens[len(prefix):],device=r.device)
            losses=torch.nn.functional.cross_entropy(logits,targets,reduction="none")
            scores.append(dict(prompt=p,completion=c,tokens=targets.tolist(),prefix=prefix,mean_nll=losses.mean().item(),
                               top1=float((logits.argmax(-1)==targets).float().mean())))
        samples.append(dict(model=name,snapshot=r.meta["snapshot"],scores=scores,mean_prompt_nll=float(np.mean([s["mean_nll"] for s in scores]))))
    compare=None
    if len(samples)==2:
        a,b=samples
        if any(x["tokens"]!=y["tokens"] or x["prefix"]!=y["prefix"] for x,y in zip(a["scores"],b["scores"])):
            raise ValueError("逐 Token 对照需要前缀及续写的分词一致")
        delta=np.array([y["mean_nll"]-x["mean_nll"] for x,y in zip(a["scores"],b["scores"])])
        ci=np.quantile(np.random.default_rng(spec.seed).choice(delta,(2000,len(delta))).mean(1),[.025,.975]).tolist() if len(delta)>1 else None
        compare=dict(n=len(delta),unit="prompt",mean_delta_nll=float(delta.mean()),bootstrap95=ci)
    result=dict(evaluation=job,spec=spec.model_dump(),samples=samples,comparison=compare)
    folder=STATE/"evaluations"
    folder.mkdir(exist_ok=True)
    (folder/(job+".json")).write_text(json.dumps(result,ensure_ascii=False),encoding="utf8")
    return result
