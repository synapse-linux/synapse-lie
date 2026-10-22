#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
import copy
import importlib.util
from pathlib import Path
import struct

path=Path(__file__).with_name('review-hc-q8-norm-view.py')
spec=importlib.util.spec_from_file_location('hqv_review',path)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
refused=[]
def bad(name,fn):
    try:fn()
    except (ValueError,KeyError,IndexError):refused.append(name)
    else:raise AssertionError('Invalid control accepted: '+name)

count=(m.D+2*m.G)*4
res=bytearray(b'\xa5'*count);norm=res.copy()
gamma=bytearray(b'\xa5'*count);scales=bytearray(b'\xa5'*((4+2*m.G)*4))
for stream in range(4):struct.pack_into('<f',scales,(m.G+stream)*4,1+stream)
for i in range(m.D):
    g=1+i/65536
    struct.pack_into('<f',res,(m.G+i)*4,.25)
    struct.pack_into('<f',gamma,(m.G+i)*4,g)
    struct.pack_into('<f',norm,(m.G+i)*4,m.f32(.25*m.f32(g*(1+i//m.H))))
assert m.norm_proof(res,norm,gamma,scales,1)>40
wrong=norm.copy();struct.pack_into('<f',wrong,m.G*4,42)
bad('equal-but-wrong-normalized-value',lambda:m.norm_proof(res,wrong,gamma,scales,1))
wrong_scale=scales.copy();struct.pack_into('<f',wrong_scale,m.G*4,0)
bad('zero-scale',lambda:m.norm_proof(res,norm,gamma,wrong_scale,1))
wrong_scale=scales.copy();struct.pack_into('<f',wrong_scale,m.G*4,float('nan'))
bad('nonfinite-scale',lambda:m.norm_proof(res,norm,gamma,wrong_scale,1))
bad('short-factor',lambda:m.norm_proof(res,norm,gamma[:-4],scales,1))
bad('short-normalized',lambda:m.norm_proof(res,norm[:-4],gamma,scales,1))
wrong_streams=scales.copy()
struct.pack_into('<4f',wrong_streams,m.G*4,4,2,3,1)
bad('wrong-stream-mapping',lambda:m.norm_proof(res,norm,gamma,wrong_streams,1))
# This concrete F32 triple separates the multiply trees; easy powers of two
# would let a reassociated, numerically different implementation pass.
r,g,s=0.6502882242202759,1.438017725944519,1.555604100227356
assert m.f32(r*m.f32(s*g)) != m.f32(m.f32(r*s)*g)
round_res,round_gamma,round_norm=res.copy(),gamma.copy(),norm.copy()
round_scales=scales.copy()
struct.pack_into('<f',round_scales,m.G*4,s)
for i in range(m.H):
    struct.pack_into('<f',round_res,(m.G+i)*4,r)
    struct.pack_into('<f',round_gamma,(m.G+i)*4,g)
    struct.pack_into('<f',round_norm,(m.G+i)*4,m.f32(r*m.f32(s*g)))
assert m.norm_proof(round_res,round_norm,round_gamma,round_scales,1)>40
struct.pack_into('<f',round_norm,m.G*4,m.f32(m.f32(r*s)*g))
bad('reassociated-F32-multiply-tree',lambda:m.norm_proof(
    round_res,round_norm,round_gamma,round_scales,1))
z=bytes(norm[:16384]);m.check_chunk(z,z,0,count,4)
wrong=bytearray(z);wrong[m.G*4]^=1
bad('one-bit-output',lambda:m.check_chunk(z,wrong,0,count,4))
wrong=bytearray(z);wrong[0]=0
bad('equal-but-wrong-guard',lambda:m.check_chunk(wrong,wrong,0,count,4))
wrong=bytearray(z);wrong[m.G*4:m.G*4+4]=b'\xa5'*4
bad('equal-but-unwritten-output',lambda:m.check_chunk(wrong,wrong,0,count,4))
wrong=bytearray(z);struct.pack_into('<f',wrong,m.G*4,float('inf'))
bad('equal-but-nonfinite-output',lambda:m.check_chunk(wrong,wrong,0,count,4))
logs=[]
for i,n in enumerate(m.ROWS):
    r=dict(record=i,rows=n,kind='timing-reference'if i==8 else'case'if i<10 else'graph',
           full_array_pairs=8,exact=True,elided_unchanged=True,inject_inplace=True,shared_half_arena=True)
    if i>=10:r.update(pattern=1 if i==10 else 2 if i==11 else 3,replay=max(0,i-12),nodes=6,bound_functions=5)
    logs.append(r)
logs.extend(dict(timing_trial=i,warmup=i<2,first=i%2,calls=4,parent_ms=4.,candidate_ms=3.,
    full_array_pairs=8,matches_retained_reference=True)for i in range(8))
logs.append(dict(complete=True,records=15,graph_replays=5,array_pairs=120,timed_full_array_pairs=64,
                 retired=True,archive_closed=True,model_inference=False))
assert m.transcript(logs)['improving_pairs']==6
for name,edit in [
    ('missing-record',lambda x:x.pop(0)),
    ('wrong-row',lambda x:x[0].update(rows=2048)),
    ('wrong-graph',lambda x:x[10].update(nodes=3)),
    ('wrong-kernel-binding',lambda x:x[10].update(bound_functions=3)),
    ('wrong-injection-alias',lambda x:x[0].update(inject_inplace=False)),
    ('wrong-half-arena',lambda x:x[0].update(shared_half_arena=False)),
    ('unretired',lambda x:x[-1].update(retired=False)),
    ('wrong-timing-order',lambda x:x[-2].update(first=0)),
    ('missing-full-time-output-check',lambda x:x[-2].update(matches_retained_reference=False)),
    ('invalid-timing',lambda x:x[-2].update(candidate_ms=0)),
    ('warmup-as-measurement',lambda x:x[-2].update(warmup=True))]:
    x=copy.deepcopy(logs);edit(x);bad(name,lambda:m.transcript(x))
print('HC Q8 normalized-view CPU review: mathematical/byte/guard checks and',len(refused),'negative controls passed')
