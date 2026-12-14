import json
import uuid
import optuna
import torch
from .contracts import Rule,Study
from .engine import apply_rules
from .models import STATE,resolve
from .research import study


def optimize(job,spec,r,progress):
    a=resolve(r.meta,spec.address)
    if r.meta.get("expert_width"):raise ValueError("当前搜索插件针对稠密通道")
    if spec.target>=r.meta["vocab"]:raise ValueError("目标 Token 越界")
    if len(spec.prompts)*spec.trials+len(spec.holdout)*5>spec.max_forwards:raise ValueError("前向预算不足")
    sequences=[r.encode(text) for text in spec.prompts]
    if any(not 0<len(s)<=128 for s in sequences):raise ValueError("每个提示限 128 个 Token")
    def score(trial):
        dose=trial.suggest_float("dose",spec.lower,spec.upper)
        rule=Rule(address=spec.address,op="add",value=dose)
        outcomes=[]
        def hook(module,args):
            return (apply_rules(args[0],[(rule,a["channel"],None)],args[0].shape[1]),)
        h=r.projection(a["layer"]).register_forward_pre_hook(hook)
        try:
            with torch.inference_mode():
                for ids in sequences:
                    progress(f"Optuna trial {trial.number+1}/{spec.trials}")
                    outcomes.append(r.forward(ids)[-1].float().softmax(-1)[spec.target].item())
        finally:h.remove()
        return sum(outcomes)/len(outcomes)
    search=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=spec.seed),
           storage="sqlite:///"+(STATE/"optuna.sqlite").as_posix(),study_name=job)
    search.optimize(score,n_trials=spec.trials)
    best=search.best_params["dose"]
    check=study(uuid.uuid4().hex,Study(model=spec.model,address=spec.address,target=spec.target,
                prompts=spec.prompts,holdout=spec.holdout,doses=[best],seed=spec.seed,max_forwards=2000),r,progress)
    return dict(search=job,backend="optuna.samplers.TPESampler",best_dose=best,discovery_score=search.best_value,
                trials=[{"dose":t.params.get("dose"),"value":t.value} for t in search.trials],verification=check)
