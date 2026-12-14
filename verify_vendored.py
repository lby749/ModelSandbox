import json
import statistics
import time
from pathlib import Path

import torch
from pyvene.models.interventions import VanillaIntervention
from vendor.pyvene_core.intervention_utils import _do_intervention_by_swap


def localized(x,value):
    base=x.clone().unsqueeze(-1)
    return _do_intervention_by_swap(base,x.new_tensor(value).expand_as(base),mode="interchange",interchange_dim=1).squeeze(-1)


def original(x,value):
    base=x.clone().unsqueeze(-1)
    return VanillaIntervention(embed_dim=1)(base,torch.full_like(base,value)).squeeze(-1)


def main():
    checks=[]
    for dtype in (torch.float32,torch.bfloat16):
        for device in (["cpu","cuda"] if torch.cuda.is_available() else ["cpu"]):
            for count in (0,1,8,129):
                x=torch.randn(1,count,dtype=dtype,device=device,requires_grad=True)
                a,b=original(x,.125),localized(x,.125)
                assert torch.equal(a,b) and torch.equal(torch.autograd.grad(a.sum(),x)[0],torch.autograd.grad(b.sum(),x)[0])
                checks.append(dict(dtype=str(dtype),device=device,positions=count))
    x=torch.ones(1,32)
    timing={}
    for name,fn in (("module_per_step",original),("integrated_kernel",localized)):
        times=[]
        for trial in range(7):
            start=time.perf_counter()
            for _ in range(1000):fn(x,.125)
            times.append(time.perf_counter()-start)
        timing[name]=statistics.median(times)
    Path("evidence/interchange-optimization.json").write_text(json.dumps(dict(
        exact_value_and_gradient=checks,seconds_per_1000_calls=timing,speedup=timing["module_per_step"]/timing["integrated_kernel"]),indent=2))


if __name__=="__main__":main()
