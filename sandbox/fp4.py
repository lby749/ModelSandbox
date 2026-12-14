"""E2M1 element values, packed two per byte. Each 32-element block has a separate FP32 peak."""
import numpy as np

LEVELS=np.array([0,.5,1,1.5,2,3,4,6],dtype=np.float64)
MID=(LEVELS[:-1]+LEVELS[1:])/2
BLOCK=32


def encode(values):
    v=np.asarray(values,dtype=np.float32)
    width=v.shape[-1]
    padded=np.pad(v,[(0,0)]*(v.ndim-1)+[(0,(-width)%BLOCK)])
    blocks=padded.reshape(*v.shape[:-1],-1,BLOCK)
    finite=np.isfinite(blocks)
    magnitude=np.where(finite,np.abs(blocks),0)
    peak=magnitude.max(axis=-1)
    norm=magnitude.astype(np.float64)/np.where(peak>0,peak,1)[...,None]*6
    lower=np.searchsorted(MID,norm).astype(np.uint8)
    # Ties round to the even mantissa code.
    lower+=((lower%2==1)&(lower<7)&(norm==MID[np.minimum(lower,6)])).astype(np.uint8)
    codes=(lower|(np.signbit(blocks).astype(np.uint8)<<3)).reshape(padded.shape)[...,:width]
    if width%2:codes=np.pad(codes,[(0,0)]*(v.ndim-1)+[(0,1)])
    packed=codes[...,::2]|(codes[...,1::2]<<4)
    return packed,peak,pack_special(v)


def pack_special(v):
    width=v.shape[-1];special=None
    if not np.isfinite(v).all():
        status=np.select([np.isnan(v),np.isposinf(v),np.isneginf(v)],[1,2,3],default=0).astype(np.uint8)
        status=np.pad(status,[(0,0)]*(v.ndim-1)+[(0,(-width)%4)])
        special=status[...,::4]|(status[...,1::4]<<2)|(status[...,2::4]<<4)|(status[...,3::4]<<6)
    return special


def decode(codes,peaks,cols,special=None):
    nibble=(codes[...,cols//2]>>((cols%2)*4).astype(np.uint8))&15
    absolute=(LEVELS[nibble&7]/6)*peaks[...,cols//BLOCK]
    result=np.where(nibble&8,-absolute,absolute).astype(np.float32)
    return restore_special(result,special,cols)


def restore_special(result,special,cols):
    if special is not None:
        status=(special[...,cols//4]>>((cols%4)*2).astype(np.uint8))&3
        for flag,value in ((1,np.nan),(2,np.inf),(3,-np.inf)):result[status==flag]=value
    return result


def error_bound(peak):
    return float(peak)*(1/6+np.finfo(np.float32).eps.item())+float(np.nextafter(np.float32(0),np.float32(1)))
