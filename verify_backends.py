"""Compare candidate backends against the same Qwen reference, input and operation."""
import json
import traceback
from pathlib import Path

import torch

from sandbox.models import Runtime,location


def reference(r,ids):
    proj=r.projection(0)
    saved=[]
    def zero(m,args):
        z=args[0].clone()
        z[0,-1,0]=0
        return (z,)
    def watch(m,args):saved.append(args[0].detach().clone())
    h=proj.register_forward_pre_hook(watch)
    try:original=r.model(input_ids=ids,use_cache=False).logits
    finally:h.remove()
    h=proj.register_forward_pre_hook(zero)
    try:edited=r.model(input_ids=ids,use_cache=False).logits
    finally:h.remove()
    return original,saved[0],edited


def nnsight_check(r,ids):
    from nnsight import NNsight
    wrapped=NNsight(r.model)
    with wrapped.trace(input_ids=ids,use_cache=False):
        z=wrapped.model.layers[0].mlp.down_proj.input.clone().save()
        logits=wrapped.output.logits.save()
    with wrapped.trace(input_ids=ids,use_cache=False):
        wrapped.model.layers[0].mlp.down_proj.input[0,-1,0]=0
        edited=wrapped.output.logits.save()
    return logits,z,edited


def tl_check(r,ids):
    from transformer_lens import TransformerBridge
    bridge=TransformerBridge.boot_transformers(str(location("qwen")),hf_model=r.model,
                tokenizer=r.tokenizer,device="cpu",dtype=torch.float32)
    name="blocks.0.mlp.hook_post"
    logits,cache=bridge.run_with_cache(ids,names_filter=[name],prepend_bos=False)
    def zero(z,hook):
        out=z.clone()
        out[0,-1,0]=0
        return out
    edited=bridge.run_with_hooks(ids,fwd_hooks=[(name,zero)],prepend_bos=False)
    return logits,cache[name],edited


if __name__=="__main__":
    result={}
    with torch.no_grad():
        for key,check in [("nnsight",nnsight_check),("TransformerLens",tl_check)]:
            try:
                r=Runtime("qwen")
                ids=torch.tensor([r.encode("山川与河流")])
                direct=reference(r,ids)
                answer=check(r,ids)
                errors=[float((a-b).abs().max()) for a,b in zip(answer,direct)]
                result[key]={"passed":max(errors)<1e-5,"logits_native_edited_errors":errors,"snapshot":r.meta["snapshot"],"ids":ids.tolist()}
            except Exception:
                result[key]={"passed":False,"error":traceback.format_exc()[-3600:]}
            print(key,result[key]["passed"],flush=True)
            Path("evidence/backend-comparison.json").write_text(json.dumps(result,indent=2),encoding="utf8")
