#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent saved-array review of the complete HC Q8 normalized view."""
from array import array
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

G, H, D = 16, 2560, 10240
SLOTS = [0, 6, 8, 11, 12, 13, 15, 5]
ROWS = [96,97,127,128,257,1024,2047,2048,2048,2049,128,128,128,128,128]

def read(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise ValueError('Truncated full-array archive')
    return data

def f32(v):
    return struct.unpack('<f', struct.pack('<f', v))[0]

def shape(n, slot):
    elements = {0:n*D, 6:n*D, 8:n*12, 11:n*320, 12:n*320,
                13:n*H, 14:n*H, 15:((n+127)//128)*8*80*576, 5:n*D}
    width = 1 if slot==15 else 2 if slot in (6,12,14) else 4
    return elements[slot], width

def check_chunk(a, b, offset, count, width):
    if len(a) != len(b) or a != b or len(a) != min(16384,count-offset):
        raise ValueError('Complete output arrays differ or are short')
    for lo, hi in [(0,G*width),(count-G*width,count)]:
        start, stop = max(lo,offset), min(hi,offset+len(a))
        if stop>start and a[start-offset:stop-offset] != b'\xa5'*(stop-start):
            raise ValueError('Guard changed')
    first, last = max(G*width,offset), min(count-G*width,offset+len(a))
    if width in (2,4) and last>first:
        values=array('I' if width==4 else 'H')
        values.frombytes(a[first-offset:last-offset])
        mask=0x7f800000 if width==4 else 0x7c00
        if any(v&mask==mask for v in values):
            raise ValueError('Nonfinite published output')
        if width==4 and any(v==0xa5a5a5a5 for v in values):
            raise ValueError('Required F32 output not written')

def norm_proof(residual, normalized, gamma, scales, n):
    if len(residual)!=len(normalized):
        raise ValueError('Normalized proof shape')
    if len(residual)!=(n*D+2*G)*4 or len(gamma)!=(D+2*G)*4 or len(scales)!=(n*4+2*G)*4:
        raise ValueError('Normalized proof factors are short')
    for data in [residual,normalized,gamma,scales]:
        if data[:G*4]!=b'\xa5'*(G*4) or data[-G*4:]!=b'\xa5'*(G*4):
            raise ValueError('Normalized proof guard')
    indices=set(range(0,n*D,257)) | {n*D-1}
    indices.update((r*4+s)*H for r in range(n) for s in range(4))
    for i in sorted(indices):
        row,col=divmod(i,D)
        r=struct.unpack_from('<f',residual,(G+i)*4)[0]
        g=struct.unpack_from('<f',gamma,(G+col)*4)[0]
        scale=struct.unpack_from('<f',scales,(G+row*4+col//H)*4)[0]
        if not all(map(math.isfinite,[r,g,scale])) or scale<=0:
            raise ValueError('Invalid normalized view input')
        want=struct.pack('<f',f32(r*f32(scale*g)))
        if normalized[(G+i)*4:(G+i+1)*4]!=want:
            raise ValueError('Independent F32 normalized value differs')
    return len(indices)

def transcript(logs):
    records=[x for x in logs if 'record' in x]
    if len(records)!=15:
        raise ValueError('Incomplete retained records')
    for i,(row,n) in enumerate(zip(records,ROWS)):
        kind='timing-reference' if i==8 else 'case' if i<10 else 'graph'
        expected=dict(record=i,rows=n,kind=kind,full_array_pairs=8,exact=True,elided_unchanged=True,inject_inplace=True,shared_half_arena=True)
        if i>=10:
            expected.update(pattern=1 if i==10 else 2 if i==11 else 3,replay=max(0,i-12),nodes=6,bound_functions=5)
        if row!=expected:
            raise ValueError('Retained record order or contract differs')
    expected=dict(complete=True,records=15,graph_replays=5,array_pairs=120,
                  timed_full_array_pairs=64,retired=True,archive_closed=True,model_inference=False)
    if logs[-1]!=expected or len(logs)!=24:
        raise ValueError('Incomplete retirement/transcript')
    timings=[x for x in logs if 'timing_trial' in x]
    if len(timings)!=8:
        raise ValueError('Missing paired timing')
    for i,t in enumerate(timings):
        if (t['timing_trial']!=i or t['warmup']!=(i<2) or t['first']!=i%2 or
            t['calls']!=4 or t['full_array_pairs']!=8 or not t['matches_retained_reference'] or
            any(not math.isfinite(t[k]) or t[k]<=0 for k in ['parent_ms','candidate_ms'])):
            raise ValueError('Unmatched or invalid timing')
    used=timings[2:]
    a=sum(t['parent_ms'] for t in used)/24
    b=sum(t['candidate_ms'] for t in used)/24
    return dict(pairs=timings,parent_ms=a,candidate_ms=b,latency_delta_pct=100*(b/a-1),
                speed_delta_pct=100*(a/b-1),improving_pairs=sum(t['candidate_ms']<t['parent_ms']for t in used))

def check(root, wanted):
    if sys.byteorder!='little':
        raise ValueError('Explicit little-endian host required')
    root=Path(root)
    if hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()!=wanted:
        raise ValueError('Frozen plan mismatch')
    p=json.loads((root/'plan.json').read_text())
    if p['schema']!='synapse-lie.hc-q8-norm-view-component.v1' or p['cases']!=['fixture']:
        raise ValueError('Wrong component scope')
    timing=transcript([json.loads(l)for l in(root/'fixture.jsonl').read_text().splitlines()])
    if json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']!=0:
        raise ValueError('Fixture failed')
    hashes=[];proofs=0;total_bytes=0
    with gzip.open(root/'arrays.bin.gz','rb')as stream:
        if read(stream,8)!=b'LIEHQV02':raise ValueError('Wrong array schema')
        for serial,n in enumerate(ROWS):
            retained={}
            for slot in SLOTS:
                active,width=shape(n,slot);count=(active+2*G)*width
                if struct.unpack('<5Q',read(stream,40))!=(serial,n,slot,width,count):
                    raise ValueError('Array role/shape/order differs')
                ha,hb=hashlib.sha256(),hashlib.sha256();keep=bytearray()
                for offset in range(0,count,16384):
                    z=min(16384,count-offset);a,b=read(stream,z),read(stream,z)
                    check_chunk(a,b,offset,count,width);ha.update(a);hb.update(b)
                    if slot in (0,5):keep.extend(a)
                if slot in (0,5):retained[slot]=bytes(keep)
                hashes.append(dict(record=serial,slot=slot,width=width,bytes=count,
                    parent_sha256=ha.hexdigest(),candidate_sha256=hb.hexdigest(),
                    candidate_origin='CPU reconstruction from retained GPU residual/scales'if slot==5 else'GPU output'))
                total_bytes+=count*2
            sizes=struct.unpack('<4Q',read(stream,32))
            if sizes!=(serial,(D+2*G)*4,(n*4+2*G)*4,n*D):
                raise ValueError('Missing normalized proof factors')
            gamma,scales=read(stream,sizes[1]),read(stream,sizes[2])
            proofs+=norm_proof(retained[0],retained[5],gamma,scales,n)
        if stream.read(1):raise ValueError('Trailing or duplicate array records')
    return dict(full_array_pairs=len(hashes),full_array_bytes_compared=total_bytes,
        GPU_full_array_pairs=sum(h['slot']!=5 for h in hashes),
        CPU_normalized_reconstruction_pairs=sum(h['slot']==5 for h in hashes),
        array_sha256=hashes,independent_F32_samples=proofs,timing=timing,
        GPU_normalized_materialization_elided=True,CPU_reconstruction_pair_separately_labelled=True,
        model_selected=False,quality_assessed=False,model_throughput_claim=False)

if __name__=='__main__':
    root=Path(sys.argv[1]);wanted=sys.argv[2];result=dict(passed=False,plan_sha256=wanted)
    try:result.update(check(root,wanted),passed=True)
    except Exception as exc:result['error']=repr(exc)
    (root/'numerical-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k!='array_sha256'}))
    raise SystemExit(0 if result['passed']else 1)
