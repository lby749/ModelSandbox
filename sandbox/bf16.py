"""Native, unscaled BF16 storage, using round-to-nearest with ties to even."""
import math
import numpy as np


def encode(values):
    words=np.asarray(values,dtype=np.float32).view(np.uint32)
    high=words>>16
    codes=((words+np.uint32(0x7fff)+(high&1))>>16).astype(np.uint16)
    nan=(words&0x7fffffff)>0x7f800000
    # Keep the sign and upper payload. A NaN with payload only in the discarded bits
    # needs a nonzero retained payload to remain a NaN.
    nan_codes=np.where((high&0x7f)!=0,high,high|0x40)
    return np.where(nan,nan_codes,codes).astype(np.uint16)


def decode(codes):
    return (np.asarray(codes,dtype=np.uint32)<<16).view(np.float32)


def finite_overflow(values,codes):
    return np.isfinite(values)&((codes&0x7fff)==0x7f80)


def is_exact(values,codes):
    return np.array_equal(np.asarray(values,dtype=np.float32).view(np.uint32),codes.astype(np.uint32)<<16)


def error_bound(value):
    word=np.float32(value).view(np.uint32).item()
    exponent=(word>>23)&255
    return math.ldexp(1.0,max(exponent,1)-135)
