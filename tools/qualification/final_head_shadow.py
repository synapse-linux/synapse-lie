# SPDX-License-Identifier: MIT
"""Evaluate the Qwen final HC mixer and selected output rows on one captured input.

All sums use binary64. The only activation rounding variant here is the last
Q8_0 input to the output projection. This is a component check, not a forward.
"""
import array
import hashlib
import math
import os
import struct
import sys

STREAMS, WIDTH, RANK, VOCAB = 4, 2560, 320, 248320
# Original Q2 catalog, checked before the first tensor read. Matrices use
# GGUF's contiguous dimension first. These offsets include data alignment.
CATALOG_BYTES = 11025350
CATALOG_SHA = '2c1fe3665e20b93beeaffe73bb6329ec010eee5882a1a84f768392d0787f434d'
DATA = 11025376
EOS, USE = 248046, 5272
TENSOR_OFFSETS = {'output':1271398400, 'norm':1946828800, 'down':1946869760, 'up':1953423360}
EPSILON = struct.unpack('<f',struct.pack('<f',1e-6))[0]


def read_exact(fd, length, offset):
    data = os.pread(fd, length, offset)
    if len(data) != length:
        raise ValueError('short GGUF read')
    return data


def half_matrix(data):
    return array.array('d', (x for x, in struct.iter_unpack('<e', data)))


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def multiply(weights, x):
    width = len(x)
    if not width or len(weights) % width:
        raise ValueError('matrix geometry')
    return [math.fsum(a*b for a,b in zip(weights[i:i+width], x, strict=True))
            for i in range(0,len(weights),width)]


def mix(residual, gamma, down, up, width, streams, epsilon):
    if len(residual) != streams*width or len(gamma) != len(residual):
        raise ValueError('HC shape')
    normalized = []
    for s in range(0,len(residual),width):
        branch = residual[s:s+width]
        inv = 1.0 / math.sqrt(math.fsum(x*x for x in branch)/width + epsilon)
        normalized.extend(x*g*inv for x,g in zip(branch,gamma[s:s+width],strict=True))
    low = [v/streams for v in multiply(down,normalized)]
    gate = multiply(up,[v*sigmoid(v) for v in low])
    if len(gate) != len(normalized):
        raise ValueError('HC rank')
    gated = [v*sigmoid(g) for v,g in zip(normalized,gate,strict=True)]
    return [math.fsum(gated[d::width])/streams for d in range(width)]


def q8_input(x):
    if len(x) % 32:
        raise ValueError('Q8 block geometry')
    out = []
    for i in range(0,len(x),32):
        block=x[i:i+32]
        scale=max(map(abs,block))/127
        half=struct.unpack('<e',struct.pack('<e',scale))[0]
        out.extend(half*round(v/scale) if scale else 0.0 for v in block)
    return out


def output_row(data):
    out=[]
    for entry in struct.iter_unpack('<e32b',data):
        out.extend(entry[0]*v for v in entry[1:])
    return out


def dot(a,b):
    return math.fsum(i*j for i,j in zip(a,b,strict=True))


def shadow(model, residual_file, logits_file, expected_stat, *, mixed_file=None):
    if sys.byteorder != 'little':
        raise ValueError('native row endianness')
    residual = array.array('f',residual_file.read_bytes())
    logits = array.array('f',logits_file.read_bytes())
    if len(logits)!=VOCAB or len(residual)!=STREAMS*WIDTH or not all(map(math.isfinite,residual)):
        raise ValueError('invalid captured row')
    mixed = None
    if mixed_file is not None:
        mixed = array.array('f', mixed_file.read_bytes())
        if len(mixed) != WIDTH or not all(map(math.isfinite,mixed)):
            raise ValueError('invalid mixed output')
    prefix = logits[:WIDTH].tobytes()
    if any(residual[i:i+WIDTH].tobytes() == prefix for i in range(0,len(residual),WIDTH)):
        raise ValueError('residual stream duplicates the output logit prefix')
    if mixed is not None and mixed.tobytes() == prefix:
        raise ValueError('mixed row duplicates the output logit prefix')
    fd=os.open(model,os.O_RDONLY|os.O_CLOEXEC|os.O_NOFOLLOW|os.O_NOATIME)
    try:
        def identity():
            st=os.fstat(fd)
            return dict(bytes=st.st_size,device=st.st_dev,inode=st.st_ino,
                        mtime_ns=st.st_mtime_ns,ctime_ns=st.st_ctime_ns)
        if identity()!=expected_stat or hashlib.sha256(read_exact(fd,CATALOG_BYTES,0)).hexdigest()!=CATALOG_SHA:
            raise ValueError('original catalog or file identity mismatch')
        def tensor(key,size):
            return read_exact(fd,size,DATA+TENSOR_OFFSETS[key])
        size=STREAMS*WIDTH
        gamma=array.array('f',tensor('norm',size*4))
        down=half_matrix(tensor('down',size*RANK*2))
        up=half_matrix(tensor('up',size*RANK*2))
        x=mix(residual,gamma,down,up,WIDTH,STREAMS,EPSILON)
        xq=q8_input(x)
        observed_q8 = q8_input(mixed) if mixed is not None else None
        # Spread 32 other fixed token IDs across the vocabulary. Their agreement
        # checks the captured row independently of the two disputed logits.
        ids=[EOS,USE]+[29+7691*i for i in range(32)]
        rows={}
        row_bytes=WIDTH//32*34
        for token in ids:
            w=output_row(read_exact(fd,row_bytes,DATA+TENSOR_OFFSETS['output']+token*row_bytes))
            rows[str(token)]=dict(native=logits[token], fp64=dot(w,x), fp64_then_q8=dot(w,xq))
            if observed_q8 is not None:
                rows[str(token)]['observed_mixed_then_q8'] = dot(w,observed_q8)
        if identity()!=expected_stat:
            raise ValueError('model changed during component check')
    finally:
        os.close(fd)
    result = dict(rows=rows,streams=STREAMS,width=WIDTH,rank=RANK,epsilon=EPSILON,
                  header_sha256=CATALOG_SHA,weight_bytes=size*4+size*RANK*4+len(ids)*row_bytes)
    if mixed is not None:
        differences = [a-b for a,b in zip(x,mixed,strict=True)]
        result['mixer_rms_error'] = math.sqrt(dot(differences,differences)/WIDTH)
        result['mixer_max_error'] = max(map(abs,differences))
    return result
