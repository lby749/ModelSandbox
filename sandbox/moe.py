"""Observe the eager Granite expert's actual linear input while keeping upstream routing."""
import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode


class ExpertInputs(TorchFunctionMode):
    def __init__(self,r,layer,modify,columns=None,observer=None):
        super().__init__()
        self.module=r.blocks[layer].block_sparse_moe.experts
        self.width=r.meta["expert_width"]
        self.count=r.meta["experts"]
        self.by_pointer={self.module.down_proj[e].data_ptr():e for e in range(self.count)}
        self.modify=modify
        self.observer=observer
        self.route=None
        self.columns=columns
        self.pieces={}
        if columns is not None:
            for e in range(self.count):
                left,right=columns.searchsorted([e*self.width,(e+1)*self.width])
                self.pieces[e]=(slice(left,right),torch.tensor(columns[left:right]-e*self.width,device=r.device,dtype=torch.long))

    def begin(self,module,args):
        x,self.route,self.weights=args
        if self.observer is None:
            self.pre=x.new_full((1,len(x),self.count*self.width if self.columns is None else len(self.columns)),float("nan"))
            self.post=self.pre.clone()
        self.seen=set()

    def __torch_function__(self,func,types,args=(),kwargs=None):
        if func is F.linear and self.route is not None and len(args)>=2:
            e=self.by_pointer.get(args[1].data_ptr())
            if e is not None:
                _,idx=torch.where(self.route.T==e)
                z=args[0]
                cols=slice(e*self.width,(e+1)*self.width)
                subset=None
                if self.columns is not None:cols,subset=self.pieces[e]
                if self.observer is None:self.pre[0,idx,cols]=z if subset is None else z.index_select(1,subset)
                changed=self.modify(e,idx,z,self.route.shape[0])
                if self.observer is None:self.post[0,idx,cols]=changed if subset is None else changed.index_select(1,subset)
                else:self.observer(e,idx,z,changed,((self.route[idx]==e)*self.weights[idx]).sum(-1))
                self.seen.add(e)
                args=(changed,*args[1:])
        return func(*args,**(kwargs or {}))

    def finish(self):
        expected=set(self.route.flatten().tolist())
        if self.seen!=expected:raise ValueError("执行后端没有经过已验证的专家投影采集点")
        self.route=None
