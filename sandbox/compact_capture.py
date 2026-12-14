"""Sampled activation storage. The logical tensor uses the model's original coordinates."""
from functools import lru_cache
import numpy as np
import torch
from . import bf16,fp4


def encode_stages(fields,values,count,precision,statistics_only):
    for stage,data in values.items():
        v=data[:,:count]
        if statistics_only:v=np.full_like(v,np.nan)
        if stage=="post" and np.array_equal(v.view(np.uint32),values["pre"][:,:count].view(np.uint32)):continue
        if precision=="fp32":fields[stage]=v;continue
        if precision=="bf16":
            codes=bf16.encode(v);fields[stage]=codes
            indices=np.flatnonzero(bf16.finite_overflow(v,codes))
            if indices.size:
                fields[stage+"_escape_ix"]=indices
                fields[stage+"_escape_values"]=v.ravel()[indices]
            fields[stage+"_exact"]=bf16.is_exact(v,codes)
            continue
        if precision=="fp4":
            codes,peaks,special=fp4.encode(v)
            fields[stage]=codes;fields[stage+"_peak"]=peaks
            if special is not None:fields[stage+"_special"]=special
            continue
        valid=np.isfinite(v)
        peak=np.max(np.where(valid,np.abs(v),0),axis=-1,keepdims=True,initial=0)
        # Normalise each row independently; scaled FP16 also accommodates activations above 65504.
        norm=np.where(peak>0,peak,1).astype(np.float32)
        scaled=np.divide(v,norm,out=np.zeros_like(v),where=valid)
        fields[stage+"_peak"]=norm
        fields[stage]=(np.where(valid,np.rint(scaled*127),-128).astype(np.int8) if precision=="int8"
                       else np.where(valid,scaled,np.nan).astype(np.float16))


class SparseMatrix:
    def __init__(self,store,stage,layer):
        self.store,self.stage,self.layer=store,stage,layer
        self.shape=store.shape
        self.dtype=np.dtype("float32")

    def __getitem__(self,key):
        row,col=key if isinstance(key,tuple) else (key,slice(None))
        rows=np.atleast_1d(np.arange(self.shape[0])[row])
        cols=np.atleast_1d(np.arange(self.shape[1])[col])
        output=np.full((len(rows),len(cols)),np.nan,np.float32)
        _,ri,rj=np.intersect1d(rows,self.store.positions,return_indices=True)
        _,ci,cj=np.intersect1d(cols,self.store.channels,return_indices=True)
        if len(ri) and len(ci):
            fields=self.store.fields;stage=self.stage
            if stage=="post" and stage not in fields:stage="pre"
            if self.store.precision=="bf16":
                data=fields[stage]
                values=bf16.decode(data[self.layer][np.ix_(rj,cj)])
                if stage+"_escape_ix" in fields:
                    flat=(self.layer*data.shape[1]+rj[:,None])*data.shape[2]+cj
                    saved=fields[stage+"_escape_ix"];indices=np.searchsorted(saved,flat)
                    hit=(indices<len(saved))&(saved[np.minimum(indices,len(saved)-1)]==flat)
                    values[hit]=fields[stage+"_escape_values"][indices[hit]]
                output[np.ix_(ri,ci)]=values
                if np.isscalar(row):output=output[0]
                return output[...,0] if np.isscalar(col) else output
            if self.store.precision=="fp4":
                special=fields.get(stage+"_special")
                output[np.ix_(ri,ci)]=fp4.decode(fields[stage][self.layer,rj],fields[stage+"_peak"][self.layer,rj],cj,
                                                special[self.layer,rj] if special is not None else None)
                if np.isscalar(row):output=output[0]
                return output[...,0] if np.isscalar(col) else output
            packed=fields[stage][self.layer][np.ix_(rj,cj)]
            values=packed.astype(np.float32)
            if self.store.precision!="fp32":
                if self.store.precision=="int8":values=np.where(packed==-128,np.nan,values/127)
                values*=fields[stage+"_peak"][self.layer,rj]
            output[np.ix_(ri,ci)]=values
        if np.isscalar(row):output=output[0]
        return output[...,0] if np.isscalar(col) else output


class CompactArrays:
    def __init__(self,path=None,fields=None):
        if fields is None:
            with np.load(path,allow_pickle=False) as z:fields={k:z[k] for k in z.files}
        self.fields=fields
        self.positions=self.fields["positions"];self.channels=self.fields["channels"]
        self.layers={int(layer):i for i,layer in enumerate(self.fields["layers"])}
        self.shape=tuple(map(int,self.fields["shape"]));self.precision=str(self.fields["precision"])

    def __contains__(self,key):
        name,_,layer=key.partition("/")
        return layer.isdecimal() and int(layer) in self.layers and (name in ("pre","post") or name.startswith("route_") and name in self.fields)

    def __getitem__(self,key):
        if key not in self:raise ValueError(f"轻量记录未保存 {key}，请用完整 FP32 档重新采集")
        name,_,layer=key.partition("/");index=self.layers[int(layer)]
        return self.fields[name][index] if name.startswith("route_") else SparseMatrix(self,name,index)

    def channels_at(self,layer,position):return self.channels if layer in self.layers and position in self.positions else np.empty(0,np.int32)

    def sampled(self,position,channel,layer=None):
        return position in self.positions and channel in self.channels

    def error_bound(self,layer,position,channel):
        if self.precision=="fp32":return 0.
        if self.precision=="bf16":
            stage="post" if "post" in self.fields else "pre"
            if bool(self.fields[stage+"_exact"]):return 0.
            code=self.fields[stage][self.layers[layer],self.positions.searchsorted(position),self.channels.searchsorted(channel)]
            if (int(code)&0x7fff)==0x7f80:return 0.  # Finite overflows have a verbatim escape.
            return bf16.error_bound(bf16.decode(code))
        name="post_peak" if "post" in self.fields else "pre_peak"
        peaks=self.fields[name][self.layers[layer],self.positions.searchsorted(position)]
        if self.precision=="fp4":return fp4.error_bound(peaks[self.channels.searchsorted(channel)//fp4.BLOCK])
        peak=float(peaks[0])
        return peak*((.5/127 if self.precision=="int8" else 2**-12)+np.finfo(np.float32).eps).item()


@lru_cache(maxsize=4)
def compact_arrays(path):
    return CompactArrays(path)
