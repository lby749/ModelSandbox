"""Run sequentially: fresh model, independent hooks, actual projection and logits."""
import argparse
import gc
import json
import platform
import time
import traceback
from contextlib import ExitStack
from pathlib import Path

import torch
import transformers

from sandbox.contracts import Rule
from sandbox.engine import apply_rules
from sandbox.models import Runtime


@torch.inference_mode()
def check(key):
    r = Runtime(key)
    ids = r.encode("山川") 
    layer = len(r.blocks)//2
    mlp = r.blocks[layer].mlp
    proj = r.projection(layer)
    saved = {}
    def save(name):
        def hook(module,args,out):
            x = out[0] if isinstance(out,tuple) else out
            saved[name] = x.detach().clone()
        return hook
    def capture(module,args):
        saved["z"] = args[0].clone()
    def pre(module,args):
        saved["x"] = args[0].clone()
    baseline = r.forward(ids)
    with ExitStack() as stack:
        stack.callback(mlp.register_forward_pre_hook(pre).remove)
        stack.callback(proj.register_forward_pre_hook(capture).remove)
        stack.callback(proj.register_forward_hook(save("y")).remove)
        stack.callback(r.blocks[-1].register_forward_hook(save("residual")).remove)
        observed = r.forward(ids)
    z = mlp.act(mlp.c_fc(saved["x"])) if r.gpt else mlp.act_fn(mlp.gate_proj(saved["x"]))*mlp.up_proj(saved["x"])
    assert list(z.shape)==[1,len(ids),r.meta["width"]]
    lens = r.lens(saved["residual"])[0]
    def error(a,b): return float((a.float()-b.float()).abs().max())
    errors = dict(observer=error(observed,baseline),native=error(z,saved["z"]),lens=error(lens,baseline))
    n = int(z[0,-1].float().abs().argmax())
    spec = Rule(address=f"L{layer}N{n}",op="add",value=1)
    def inject(module,args):
        changed = apply_rules(args[0],[(spec,n,None)],len(ids))
        assert torch.count_nonzero(changed!=args[0]).item()==1
        saved["delta"] = (changed[0,-1,n]-args[0][0,-1,n]).float()
        return (changed,)
    with ExitStack() as stack:
        stack.callback(proj.register_forward_pre_hook(inject).remove)
        stack.callback(proj.register_forward_hook(save("edited")).remove)
        edited = r.forward(ids)
    weight = proj.weight[n] if r.gpt else proj.weight[:,n]
    pred = weight.float()*saved["delta"]
    actual = saved["edited"][0,-1].float()-saved["y"][0,-1].float()
    errors.update(linear_projection=error(pred,actual),after_cleanup=error(r.forward(ids),baseline))
    for field in ("native","observer","lens","after_cleanup"):
        assert errors[field] <= 1e-5, (field,errors)
    # Each projection output is rounded independently. Bound BF16 cancellation by actual ULPs.
    projection_limit = 2*torch.finfo(z.dtype).eps*(saved["edited"][0,-1].float().abs()+saved["y"][0,-1].float().abs()+pred.abs())+1e-6
    assert ((actual-pred).abs() <= projection_limit).all(), errors
    effect = error(edited,baseline)
    assert effect>0
    return dict(model=r.meta,device=r.device,token_ids=ids,errors=errors,
                layer=layer,channel=n,logit_effect_max=effect,projection_bound_max=projection_limit.max().item())


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("models",nargs="+")
    args = p.parse_args()
    dest = Path("evidence")
    dest.mkdir(exist_ok=True)
    for key in args.models:
        then = time.perf_counter()
        try:
            item = dict(passed=True,**check(key))
        except Exception:
            item = dict(passed=False,error=traceback.format_exc())
        item.update(seconds=time.perf_counter()-then,torch=torch.__version__,transformers=transformers.__version__,host=platform.platform())
        (dest / f"{key}.json").write_text(json.dumps(item,indent=2,ensure_ascii=False),encoding="utf8")
        print(key,item["passed"],item.get("error","")[-1000:],flush=True)
        gc.collect()
