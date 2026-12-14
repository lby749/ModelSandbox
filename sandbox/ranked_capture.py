"""Single-forward selection by each executed channel's contribution to the FFN projection."""
from functools import lru_cache
import numpy as np
import torch

from .compact_capture import CompactArrays,encode_stages
from .models import canonical,resolve

CELL=np.dtype([("channel","<i4"),("pre","<f4"),("post","<f4"),("score","<f4"),("gate","<f4")])


def column_norms(runtime,i):
    if runtime.meta.get("expert_width"):
        weights=runtime.blocks[i].block_sparse_moe.experts.down_proj
        return torch.cat([torch.linalg.vector_norm(w,dim=0,dtype=torch.float32) for w in weights])
    module=runtime.projection(i);weight=module.weight
    if getattr(weight,"quant_state",None) is not None:
        from bitsandbytes.functional import dequantize_4bit
        weight=dequantize_4bit(weight.data,weight.quant_state)
    width=runtime.meta["width"]
    if weight.ndim!=2 or width not in weight.shape:raise ValueError("此投影未提供与通道地址匹配的权重矩阵")
    if weight.shape[0]!=weight.shape[1]:axis=0 if weight.shape[1]==width else 1
    else:axis=0 if isinstance(module,torch.nn.Linear) or not getattr(runtime,"gpt",False) else 1
    return torch.cat([torch.linalg.vector_norm(piece,dim=axis,dtype=torch.float32)
                      for piece in weight.split(512,dim=1-axis)])


class RankedCapture:
    def __init__(self,spec,r,layers,positions,length,links,rule_positions):
        cap=spec.capture;self.cap=cap;self.meta=r.meta;self.width=r.meta["width"]
        self.layers={layer:j for j,layer in enumerate(layers)};self.positions=set(positions)
        self.minimal=cap.profile=="minimal";self.rows={};self.peaks={};self.explicit_events={}
        self.norms={};self.runtime=r;self.edited={};self.effective_norms={};self.scale=0.;self.stats=[]
        self.pins={i:set(cap.channels or ()) for i in layers};self.pin_positions=set()
        for rule in spec.rules:
            a=resolve(r.meta,rule.address);key=(a["layer"],a["flat_channel"])
            self.pins[key[0]].add(key[1])
            if rule.position!="all":
                self.pin_positions.update((*key,p) for p in rule_positions(rule) if p in self.positions)
        for edge,a,b,original in links.edges:
            endpoints=[a,b] if edge.kind=="ffn_link" else [a]
            for item in endpoints:
                key=(item["layer"],item["flat_channel"]);self.pins[key[0]].add(key[1])
                if isinstance(edge.position,int):self.pin_positions.add((*key,edge.position))
            if edge.kind=="projection":
                self.edited.setdefault(a["layer"],{}).setdefault(a["flat_channel"],[]).append((edge.position,b["channel"],edge.value,a))
        bits={"fp4":4,"int8":8,"fp16":16,"bf16":16,"fp32":32}[cap.precision]
        self.k=(cap.top_channels if self.minimal else min(self.width,max(1,cap.budget_kib*8192//(len(layers)*len(positions)*(2*bits+64)))))
        total_pins=sum(map(len,self.pins.values()))
        if self.minimal and total_pins>self.k:raise ValueError(f"有 {total_pins} 个必保通道，极简档至少需要设置 {total_pins} 个名额")
        if not self.minimal and max(map(len,self.pins.values()))>self.k:
            raise ValueError("必保通道超过轻量预算，请增加预算或减少采集层、位置")
        self.routes={}
        if r.meta.get("expert_width") and not self.minimal:
            top=r.model.config.num_experts_per_tok
            for name,dtype in (("route_ids","int32"),("route_weights","float32")):
                self.routes[name]=np.empty((len(layers),length,top),dtype=dtype)

    def observe(self,layer,positions,before,after,base=0,gates=None):
        if layer not in self.norms:self.norms[layer]=column_norms(self.runtime,layer)
        norms=self.norms[layer][base:base+after.shape[-1]]
        pinned=sorted(n-base for n in self.pins[layer] if base<=n<base+len(norms))
        slots=0 if self.cap.channels is not None else self.k if self.minimal else self.k-len(self.pins[layer])
        for j,p in enumerate(positions):
            if p not in self.positions:continue
            gate=1. if gates is None else float(gates[j].item())
            effective=norms
            for n,edits in self.edited.get(layer,{}).items():
                if not base<=n<base+len(norms):continue
                active=tuple((col,value) for scope,col,value,_ in edits if scope=="all" or scope==p)
                if not active:continue
                key=(layer,n,active)
                if key not in self.effective_norms:
                    from .connections import weight_vector
                    w=weight_vector(self.runtime,edits[0][3]).detach().float().clone()
                    for col,value in active:w[col]=value
                    self.effective_norms[key]=torch.linalg.vector_norm(w)
                if effective is norms:effective=norms.clone()
                effective[n-base]=self.effective_norms[key]
            score=after[j].float().abs()*effective*abs(gate)
            valid=torch.isfinite(score)
            auto=score.masked_fill(~valid|(score<=0),-torch.inf)
            if pinned:auto[pinned]=-torch.inf
            if slots>=len(auto):order=torch.where(torch.isfinite(auto))[0]
            elif slots:
                threshold=auto.topk(slots,sorted=False).values.min()
                above=torch.where(auto>threshold)[0]
                ties=torch.where((auto==threshold)&torch.isfinite(auto))[0]
                order=torch.cat((above,ties[:slots-len(above)]))
            else:order=torch.empty(0,device=score.device,dtype=torch.long)
            if pinned:
                pins=torch.tensor(pinned,device=score.device)
                order=torch.cat((order,pins[valid[pins]]))
            if not order.numel():continue
            vals=torch.stack((before[j,order].float(),after[j,order].float(),score[order])).detach().cpu().numpy()
            result=np.empty(len(order),CELL);result["channel"]=order.cpu().numpy()+base
            result["pre"],result["post"],result["score"]=vals;result["gate"]=gate
            if self.minimal:self._merge_peaks(layer,p,result)
            else:
                key=(layer,p)
                previous=self.rows.get(key)
                if previous is not None:
                    result=np.concatenate((previous,result))
                    force=np.isin(result["channel"],list(self.pins[layer]))
                    candidates=result[~force];priority=np.lexsort((candidates["channel"],-candidates["score"]))
                    result=np.concatenate((result[force],candidates[priority[:slots]]))
                self.rows[key]=result

    def _merge_peaks(self,layer,pos,items):
        for item in items:
            n=int(item["channel"]);key=(layer,n)
            prev=self.peaks.get(key)
            if prev is None or (item["score"],-pos)>(prev[1]["score"],-prev[0]):self.peaks[key]=(pos,item.copy())
            if (layer,n,pos) in self.pin_positions:self.explicit_events[layer,n,pos]=item.copy()
        optional=[k for k in self.peaks if k[1] not in self.pins[k[0]]]
        optional.sort(key=lambda k:(-float(self.peaks[k][1]["score"]),*k))
        for key in optional[self.k:]:del self.peaks[key]

    def finish(self,path,length):
        if self.minimal:
            cells=dict(self.explicit_events)
            pinned=[key for key in self.peaks if key[1] in self.pins[key[0]]]
            others=sorted((key for key in self.peaks if key not in pinned),key=lambda key:(-float(self.peaks[key][1]["score"]),*key))
            for layer,n in pinned+others[:self.k-len(pinned)]:
                pos,item=self.peaks[layer,n];cells[layer,n,pos]=item
            for (layer,n,pos),item in cells.items():self.rows.setdefault((layer,pos),[]).append(item)
        keys=sorted(self.rows)
        # Group same-sized rows into banks to avoid padding sparse or MoE rows to the largest row.
        fields={"rank_version":1,"layers":np.array(list(self.layers),np.int32),"shape":[length,self.width],
                "precision":self.cap.precision,"requested_positions":np.array(sorted(p for p in self.positions if p<length),np.int32)}
        banks={};best=[];retained=set()
        for layer,pos in keys:
            row=np.sort(np.asarray(self.rows[layer,pos],dtype=CELL),order="channel")
            banks.setdefault(len(row),[]).append((layer,pos,row))
            finite=row["pre"][np.isfinite(row["pre"])]
            if len(finite):self.scale=max(self.scale,float(np.abs(finite).max()))
            # Per-row winners suffice for the navigation shortcut. Minimal retains all K winners.
            if self.cap.statistics_only:
                for stage in ("pre","post"):
                    vals=row[stage][np.isfinite(row[stage])]
                    self.stats.append(dict(layer=layer,position=pos,stage=stage,count=len(vals),mean=float(vals.mean()) if len(vals) else None,
                                           minimum=float(vals.min()) if len(vals) else None,maximum=float(vals.max()) if len(vals) else None))
            for item in row if self.minimal else row[np.argsort(-row["score"],kind="stable")[:8]]:
                best.append((float(item["score"]),layer,int(item["channel"]),pos,float(item["gate"])))
            if self.minimal:retained.update((layer,int(n)) for n in row["channel"])
        if self.cap.statistics_only:banks.clear();best.clear();keys=[]
        for k,rows in banks.items():
            prefix=f"b{k}_";items=np.stack([x[2] for x in rows])[:,None,:]
            fields[prefix+"coords"]=np.array([(i,p) for i,p,_ in rows],np.int32)
            for field in ("channel","score"):fields[prefix+field]=items[field][:,0,:]
            encoded={}
            encode_stages(encoded,{stage:items[stage] for stage in ("pre","post")},1,self.cap.precision,self.cap.statistics_only)
            fields.update({prefix+name:v for name,v in encoded.items()})
        for name,v in self.routes.items():fields[name]=v[:,:length]
        fields["banks"]=np.array(sorted(banks),np.int32)
        np.savez_compressed(path,**fields)
        best.sort(key=lambda x:(-x[0],x[1],x[2],x[3]))
        ranked=[];seen=set()
        for score,layer,n,pos,gate in best:
            if (layer,n) in seen:continue
            seen.add((layer,n))
            ranked.append(dict(address=canonical(self.meta,layer,n),layer=layer,channel=n,position=pos,score=score,
                               routed_weight=gate,pinned=n in self.pins[layer]))
            if len(ranked)>=max(8,self.cap.top_channels if self.minimal else 0):break
        return dict(profile=self.cap.profile,precision=self.cap.precision,selection="projection_contribution_v1",
                    score_definition="abs(post * route_weight) * L2(effective output projection column)",
                    selection_scope="global distinct addresses; peak observations" if self.minimal else "per layer and captured token",
                    top_channels=self.k,required_channels=sum(map(len,self.pins.values())),ranking=ranked,
                    missing_required=[canonical(self.meta,i,n) for i in self.pins for n in sorted(self.pins[i]) if (i,n) not in retained] if self.minimal else [],
                    unique_channels=len(retained) if self.minimal else None,observations=sum(k*len(v) for k,v in banks.items()),
                    positions_saved=len({p for _,p in keys}),budget_kib=self.cap.budget_kib,
                    probabilities="omitted" if self.minimal else "top8+explicit_target")


class RankedMatrix:
    def __init__(self,store,layer,stage):
        self.store=store;self.layer=layer;self.stage=stage;self.shape=store.shape;self.dtype=np.dtype("float32")

    def __getitem__(self,key):
        row,col=key if isinstance(key,tuple) else (key,slice(None))
        rr=np.atleast_1d(np.arange(self.shape[0])[row]);cc=np.atleast_1d(np.arange(self.shape[1])[col])
        out=np.full((len(rr),len(cc)),np.nan,np.float32)
        for j,p in enumerate(rr):
            loc=self.store.index.get((self.layer,int(p)))
            if loc is None:continue
            bank,slot=loc;ids=bank.ids[slot];found=np.searchsorted(ids,cc)
            hit=(found<len(ids))&(ids[np.minimum(found,len(ids)-1)]==cc)
            if hit.any():out[j,hit]=bank[f"{self.stage}/{slot}"][0,found[hit]]
        if np.isscalar(row):out=out[0]
        return out[...,0] if np.isscalar(col) else out


class RankedArrays:
    def __init__(self,path):
        self.index={};self.routes={}
        with np.load(path,allow_pickle=False) as z:
            self.layers={int(layer):j for j,layer in enumerate(z["layers"])}
            self.shape=tuple(map(int,z["shape"]));self.precision=str(z["precision"])
            for name in ("route_ids","route_weights"):
                if name in z:self.routes[name]=z[name]
            for k in z["banks"]:
                prefix=f"b{k}_";coords=z[prefix+"coords"]
                fields={name[len(prefix):]:z[name] for name in z.files if name.startswith(prefix)}
                fields.update(positions=np.array([0]),channels=np.arange(k),layers=np.arange(len(coords)),shape=(1,k),precision=self.precision)
                bank=CompactArrays(fields=fields);bank.ids=fields["channel"];bank.scores=fields["score"]
                for slot,(layer,pos) in enumerate(coords):self.index[int(layer),int(pos)]=(bank,slot)

    def __contains__(self,key):
        name,_,i=key.partition("/")
        return i.isdecimal() and int(i) in self.layers and (name in ("pre","post") or name in self.routes)

    def __getitem__(self,key):
        if key not in self:raise ValueError(f"此档位未保存 {key}，需要时请用完整档重采")
        name,_,i=key.partition("/");layer=int(i)
        return self.routes[name][self.layers[layer]] if name in self.routes else RankedMatrix(self,layer,name)

    def channels_at(self,layer,position):
        loc=self.index.get((layer,position))
        return loc[0].ids[loc[1]] if loc else np.empty(0,np.int32)

    def sampled(self,position,channel,layer):return channel in self.channels_at(layer,position)

    def score(self,layer,position,channel):
        bank,slot=self.index[layer,position]
        return float(bank.scores[slot,np.searchsorted(bank.ids[slot],channel)])

    def error_bound(self,layer,position,channel):
        bank,slot=self.index[layer,position]
        return bank.error_bound(slot,0,np.searchsorted(bank.ids[slot],channel))


@lru_cache(maxsize=4)
def ranked_arrays(path):return RankedArrays(path)
