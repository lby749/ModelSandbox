import json
import uuid
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sandbox.contracts import Experiment,Rule,Capture
from sandbox.models import Runtime,resolve
from sandbox.engine import execute,arrays,record


@torch.inference_mode()
def main():
    r=Runtime("granite-moe")
    txt="Water flows through the valley."
    ids=r.encode(txt)
    i=1
    expert=r.blocks[i].block_sparse_moe.experts
    saved={}
    def observe(m,args):
        hidden,route,weight=args
        e=route[-1,0].item()
        g,u=F.linear(hidden[-1],m.gate_up_proj[e]).chunk(2)
        saved.update(e=e,z=(m.act_fn(g)*u).float(),route=route.clone())
    with ExitStack() as stack:
        stack.callback(expert.register_forward_pre_hook(observe).remove)
        plain=r.forward(ids).float().softmax(-1)
    cap=Capture(profile="full",layers=[i,r.meta["layers"]-1])
    spec=Experiment(model="granite-moe",prompt=txt,capture=cap)
    run=uuid.uuid4().hex
    execute(run,spec,r,lambda msg:None)
    store=arrays(run)
    actual=store[f"post/{i}"][-1].reshape(r.meta["experts"],-1)
    executed=set(saved["route"][-1].tolist())
    assert set(np.flatnonzero(np.isfinite(actual).all(1)))==executed
    assert np.isnan(actual[[e for e in range(r.meta["experts"]) if e not in executed]]).all()
    e=saved["e"]
    n=int(np.nanargmax(np.abs(actual[e])))
    addr=f"L{i}E{e}N{n}"
    a=resolve(r.meta,addr)
    before=actual[e,n].item()
    np.testing.assert_allclose(store["final"][:],plain.cpu().numpy(),atol=1e-7,rtol=1e-5)
    np.testing.assert_allclose(actual[e],saved["z"].cpu().numpy(),atol=.005,rtol=.02)
    edited=uuid.uuid4().hex
    execute(edited,spec.model_copy(update={"parent":run,"rules":[Rule(address=addr,op="zero")]}),r,lambda msg:None)
    after=arrays(edited)
    change=after[f"post/{i}"][:]-after[f"pre/{i}"][:]
    assert np.count_nonzero(np.nan_to_num(change))==1
    assert after[f"post/{i}"][-1,a["flat_channel"]]==0
    tv=float(np.abs(after["final"][-1]-store["final"][-1]).sum()/2)
    assert tv>0
    result=dict(passed=True,architecture="granitemoe",operation="路由、专家原生激活、定点干预",model=r.meta,
                run=run,branch=edited,address=addr,executed=sorted(executed),experts=r.meta["experts"],before=before,after=0,
                unrouted="NaN in store; null in API",total_variation=tv,device=r.device,ids=ids)
    Path("evidence/granite-moe.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    print(addr,tv)


if __name__=="__main__":main()
