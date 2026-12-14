"""Temporary forward edits. Dense and expert identities always use the snapshot adapter."""
import re
import torch
from .models import resolve


def weight_vector(r,a):
    i,n=a["layer"],a["channel"]
    if r.meta.get("quantization"):raise ValueError("该量化后端未验证逐权重修改")
    if a["expert"] is not None:return r.blocks[i].block_sparse_moe.experts.down_proj[a["expert"],:,n]
    w=r.projection(i).weight
    return w[n,:] if r.gpt else w[:,n]


class ConnectionPlan:
    def __init__(self,r,spec):
        self.r=r;self.edges=[];self.signals={};self.layers=set()
        seen=set()
        for e in spec.connections:
            a=resolve(r.meta,e.source);self.layers.add(a["layer"])
            if e.kind=="ffn_link":
                b=resolve(r.meta,e.destination)
                if b["layer"]<=a["layer"]:raise ValueError("实验连接只允许从较早层流向较晚层")
                self.layers.add(b["layer"]);original=0.
            else:
                m=re.fullmatch(r"L(\d+)R(\d+)",e.destination,re.I)
                if not m or int(m[1])!=a["layer"]:raise ValueError("投影目标需为同层的 L层R维度")
                b=dict(layer=a["layer"],channel=int(m[2]),address=f"L{a['layer']}R{int(m[2])}")
                w=weight_vector(r,a)
                if b["channel"]>=len(w):raise ValueError("输出维度越界")
                original=w[b["channel"]].item()
            key=(e.kind,a["address"],b["address"],e.position)
            if key in seen or any(prior[:3]==key[:3] and "all" in (prior[3],e.position) for prior in seen):raise ValueError("重复连接或生效范围重叠，请修改现有连接的系数")
            seen.add(key);self.edges.append((e,a,b,original))

    def channels(self,layer,z,expert=None,indices=None):
        changed=z
        for e,a,b,_ in self.edges:
            if e.kind=="ffn_link" and b["layer"]==layer and b.get("expert")==expert:
                v=self.masked(self.signals[a["address"]],e)
                if indices is not None:v=v[:,indices]
                if changed is z:changed=z.clone()
                changed[...,b["channel"]]+=e.value*v
        for e,a,b,_ in self.edges:
            if a["layer"]!=layer or a["expert"]!=expert:continue
            value=changed[...,a["channel"]]
            if indices is not None:
                expanded=z.new_zeros(1,self.length);expanded[:,indices]=value;value=expanded
            self.signals[a["address"]]=value
        return changed

    def begin(self,length):
        self.length=length;self.signals={}
        for _,a,_,_ in self.edges:
            self.signals[a["address"]]=torch.zeros(1,length,device=self.r.device,dtype=self.r.model.lm_head.weight.dtype)

    def masked(self,v,e):
        if e.position=="all":return v
        mask=torch.arange(v.shape[-1],device=v.device)==e.position
        return v*mask

    def projection_output(self,layer,out,routing=None):
        result=out
        for e,a,b,old in self.edges:
            if e.kind!="projection" or a["layer"]!=layer:continue
            v=self.masked(self.signals[a["address"]],e)
            if routing is not None:
                ids,ws=routing
                v=v*((ids==a["expert"])*ws).sum(-1)
            if result is out:result=out.clone()
            result[...,b["channel"]]+=v.reshape(result.shape[:-1])*(e.value-old)
        return result

    def manifest(self):
        return [{**e.model_dump(),"source":a["address"],"destination":b["address"],"original_value":w}
                for e,a,b,w in self.edges]
