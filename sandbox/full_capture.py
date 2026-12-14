"""Seekable, content-deduplicated full tensor records. All coordinates stay in model space."""
import gzip
import hashlib
import io
import json
from functools import lru_cache

import numpy as np
from numcodecs import Blosc
from . import bf16,fp4

CODEC=Blosc(cname="zstd",clevel=6,shuffle=Blosc.BITSHUFFLE)


def encode_chunk(a,precision):
    if precision=="bf16":
        codes=bf16.encode(a)
        exact_kind,exact=encode_chunk(a,None)
        if bf16.finite_overflow(a,codes).any():return exact_kind,exact
        packed=CODEC.encode(codes)
        if len(exact)<=len(packed):return exact_kind,exact
        return ("bf16-exact" if bf16.is_exact(a,codes) else "bf16"),packed
    if precision:
        if precision=="fp4":
            codes,peak,special=fp4.encode(a)
        else:
            width=a.shape[-1]
            blocks=np.pad(a,((0,0),(0,(-width)%fp4.BLOCK))).reshape(len(a),-1,fp4.BLOCK)
            finite=np.where(np.isfinite(blocks),blocks,0)
            peak=np.abs(finite).max(axis=-1)
            scaled=(finite/np.where(peak>0,peak,1)[...,None]).reshape(len(a),-1)[:,:width]
            codes=np.rint(scaled*127).astype(np.int8) if precision=="int8" else scaled.astype(np.float16)
            special=fp4.pack_special(a)
        stream=io.BytesIO()
        np.savez_compressed(stream,codes=codes,peak=peak,**({"special":special} if special is not None else {}))
        packed=stream.getvalue()
        # Scaled BF16-derived activations can have more entropy than the exact original.
        exact_kind,exact=encode_chunk(a,None)
        return (exact_kind,exact) if len(exact)<=len(packed) else (precision,packed)
    raw=CODEC.encode(a)
    # Model outputs often repeat bit patterns, including probabilities derived from BF16 logits.
    # Dictionary keys are raw bits, preserving signed zero and NaN payloads in lossless mode.
    if a.size>=1024 and a.itemsize==4:
        words=a.view(np.uint32).reshape(-1)
        if np.unique(words[::max(1,len(words)//2048)]).size<=1536:
            dictionary,indices=np.unique(words,return_inverse=True)
            if len(dictionary)<=65536:
                index_dtype=np.uint8 if len(dictionary)<=256 else np.uint16
                table=CODEC.encode(dictionary)
                data=len(table).to_bytes(4,"little")+table+CODEC.encode(indices.astype(index_dtype))
                if len(data)<len(raw):return ("dict8" if index_dtype==np.uint8 else "dict16"),data
    return "bits",raw


class Sink:
    def __init__(self,writer,name):
        self.writer=writer;self.name=name
        self.oindex=self

    def __setitem__(self,key,value):
        rows,cols=key if isinstance(key,tuple) else (key,slice(None))
        meta=self.writer.tensors[self.name]
        positions=np.atleast_1d(np.arange(meta["shape"][0])[rows])
        if not isinstance(cols,slice) and list(cols)!=self.writer.channels:raise ValueError("采集通道坐标不一致")
        width=len(self.writer.channels) if meta["subset"] else meta["shape"][1]
        values=np.asarray(value,dtype=meta["dtype"]).reshape(len(positions),width)
        block_size=max(1,262144//width)
        for start in range(0,len(positions),block_size):
            a=np.ascontiguousarray(values[start:start+block_size])
            quant=self.writer.precision if meta["activation"] and self.writer.precision!="fp32" else None
            fingerprint=(a.dtype.str,a.shape,quant,hashlib.sha256(a).digest())
            index=self.writer.seen.get(fingerprint)
            if index is None:
                kind,data=encode_chunk(a,quant)
                with self.writer.path.open("ab") as stream:
                    offset=stream.tell();stream.write(data)
                index=len(self.writer.blocks);self.writer.seen[fingerprint]=index
                self.writer.blocks.append([kind,offset,len(data),list(a.shape),a.dtype.str])
            meta["chunks"].append([positions[start:start+block_size].tolist(),index])


class FullWriter:
    def __init__(self,folder,precision,channels):
        self.folder=folder;self.path=folder/"full.data";self.path.touch(exist_ok=False)
        self.precision=precision;self.channels=channels;self.tensors={};self.blocks=[];self.seen={}

    def create_array(self,name,shape,dtype,**kwargs):
        field=name.split("/")[0]
        self.tensors[name]=dict(shape=list(shape),dtype=dtype,subset=bool(self.channels) and field in ("pre","post"),
                                activation=field in ("pre","post","block_input","ffn_output","residual"),chunks=[])
        return Sink(self,name)

    def finish(self,length):
        for meta in self.tensors.values():meta["shape"][0]=length
        with gzip.open(self.folder/"full.index.json.gz","wt",encoding="utf8") as stream:
            json.dump(dict(version=1,precision=self.precision,channels=self.channels,tensors=self.tensors,blocks=self.blocks),stream,separators=(",",":"))


class Matrix:
    def __init__(self,store,meta):
        self.store=store;self.meta=meta;self.shape=tuple(meta["shape"]);self.dtype=np.dtype(meta["dtype"])

    def __getitem__(self,key):
        rows,cols=key if isinstance(key,tuple) else (key,slice(None))
        rr=np.atleast_1d(np.arange(self.shape[0])[rows]);cc=np.atleast_1d(np.arange(self.shape[1])[cols])
        dest=np.full((len(rr),len(cc)),np.nan if self.dtype.kind=="f" else 0,dtype=self.dtype)
        valid=np.arange(len(cc));physical=cc
        if self.meta["subset"]:
            ids=self.store.column_ids
            idx=np.searchsorted(ids,cc)
            valid=np.flatnonzero((idx<len(ids))&(ids[np.minimum(idx,len(ids)-1)]==cc))
            physical=idx[valid]
        for positions,index in self.meta["chunks"]:
            ix=np.searchsorted(positions,rr)
            hit=np.flatnonzero((ix<len(positions))&(np.asarray(positions)[np.minimum(ix,len(positions)-1)]==rr))
            if len(hit) and len(valid):
                chunk=self.store.chunk(index)
                if isinstance(chunk,dict):
                    target=ix[hit]
                    codes=chunk["codes"][target];peak=chunk["peak"][target]
                    special=chunk["special"][target] if "special" in chunk else None
                    precision=self.store.meta["precision"]
                    if precision=="fp4":v=fp4.decode(codes,peak,physical,special)
                    else:
                        v=codes[:,physical].astype(np.float32)
                        if precision=="int8":v/=127
                        v*=peak[:,physical//fp4.BLOCK]
                        v=fp4.restore_special(v,special,physical)
                else:v=chunk[np.ix_(ix[hit],physical)]
                dest[np.ix_(hit,valid)]=v
        if np.isscalar(rows):dest=dest[0]
        return dest[...,0] if np.isscalar(cols) else dest


class FullArrays:
    def __init__(self,folder):
        with gzip.open(folder/"full.index.json.gz","rt",encoding="utf8") as f:self.meta=json.load(f)
        self.path=folder/"full.data"
        self.column_ids=np.asarray(self.meta["channels"] or [],dtype=np.int32)
        self.chunk=lru_cache(maxsize=6)(self._chunk)

    def __contains__(self,key):return key in self.meta["tensors"]

    def __getitem__(self,key):return Matrix(self,self.meta["tensors"][key])

    def _chunk(self,index):
        kind,offset,size,shape,dtype=self.meta["blocks"][index]
        with self.path.open("rb") as stream:stream.seek(offset);data=stream.read(size)
        if kind in ("bf16","bf16-exact"):
            codes=np.frombuffer(CODEC.decode(data),dtype=np.uint16).reshape(shape)
            return bf16.decode(codes)
        if kind in ("fp4","e2m1","int8","fp16"):
            with np.load(io.BytesIO(data),allow_pickle=False) as parts:return {k:parts[k] for k in parts.files}
        if kind=="bits":return np.frombuffer(CODEC.decode(data),dtype=dtype).reshape(shape)
        length=int.from_bytes(data[:4],"little")
        table=np.frombuffer(CODEC.decode(data[4:4+length]),dtype=np.uint32)
        indices=np.frombuffer(CODEC.decode(data[4+length:]),dtype=np.uint8 if kind=="dict8" else np.uint16)
        return table[indices].view(dtype).reshape(shape)

    def error_bound(self,layer,position,channel):
        precision=self.meta["precision"]
        if precision=="fp32":return 0.
        meta=self.meta["tensors"][f"post/{layer}"]
        col=np.searchsorted(self.column_ids,channel) if meta["subset"] else channel
        for positions,index in meta["chunks"]:
            if position in positions:
                chunk=self.chunk(index)
                if self.meta["blocks"][index][0]=="bf16":return bf16.error_bound(chunk[positions.index(position),col])
                if not isinstance(chunk,dict):return 0.
                peak=chunk["peak"][positions.index(position),col//fp4.BLOCK]
                if precision=="fp4":return fp4.error_bound(peak)
                factor=.5/127 if precision=="int8" else 2**-12
                return float(peak)*(factor+np.finfo(np.float32).eps.item())+float(np.nextafter(np.float32(0),np.float32(1)))
        raise ValueError("此位置未保存误差界")


@lru_cache(maxsize=4)
def full_arrays(folder):return FullArrays(folder)
