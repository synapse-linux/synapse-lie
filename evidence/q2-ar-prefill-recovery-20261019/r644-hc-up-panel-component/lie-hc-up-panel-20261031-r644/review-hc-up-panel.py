# SPDX-License-Identifier: MIT
"""Independent saved-array and complete-consumer review; no model-rate claim."""
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import struct
import numpy as np

spec=importlib.util.spec_from_file_location('hc_array_oracle',Path(__file__).with_name('review-hc-mix-parallel.py'))
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
G,H,K=16,2560,320
ELEMENTS=10240*320

def panel_pair(original,packed,guard,raw_offset=None):
    a=np.frombuffer(original,dtype='<u2');b=np.frombuffer(packed,dtype='<u2')
    if len(a)!=ELEMENTS+2*guard or len(b)!=len(a):raise ValueError('Wrong panel extent')
    if any(not np.all(x==0xa5a5) for x in (a[:guard],a[-guard:],b[:guard],b[-guard:])):
        raise ValueError('Panel guard changed')
    weights=a[guard:-guard]
    expected=weights.reshape(4,H,K).transpose(1,0,2).reshape(40,256,10,32).transpose(0,2,1,3).reshape(-1)
    if not np.array_equal(expected,b[guard:-guard]):raise ValueError('Wrong original-F16 panel permutation')
    if raw_offset is not None:
        index=np.arange(ELEMENTS,dtype=np.uint32)
        values=((index*40503)^((index>>16)*7919)^raw_offset).astype('<u2')
        if not np.array_equal(weights,values) or not np.all(np.bincount(weights,minlength=65536)==50):
            raise ValueError('Raw pack does not cover every original half bit pattern')

def records():
    expected=[]
    for kind in (0,1):
        mode=1-kind;inject=kind==0
        expected += [(n,mode,0,inject) for n in (96,127,128,129,2047,2048,2049)]
        expected += [(128,mode,p,inject) for p in (1,2,3)]
        expected += [(129,mode,0,inject)]*3
    for cell in range(3):expected += [(2048,0 if cell==2 else 1,0,cell==1)]*3
    return expected

def timings(log):
    rows=[x for x in log if 'timing' in x]
    expected=[(cell,scope,r) for cell in range(3) for scope in range(2) for r in range(8)]
    if len(rows)!=len(expected):raise ValueError('Missing/extra timing pair')
    for serial,(x,key) in enumerate(zip(rows,expected)):
        if (x['timing'],x['cell'],x['scope'],x['round'])!=(serial,*key):raise ValueError('Wrong timing order')
        if x['bank']!=x['round']%3 or x['first']!=x['round']%2 or x['warmup']!=(x['round']<2):
            raise ValueError('Wrong timing bank/order/warmup')
        if x['calls']!=32 or x['full_outputs_equal'] is not True:raise ValueError('Unmatched complete-consumer timing')
        if any(isinstance(x[k],bool) or not isinstance(x[k],(int,float)) or
               not math.isfinite(x[k]) or x[k]<=0 for k in ('native_ms','panel_ms')):
            raise ValueError('Invalid device-event duration')
    result=[]
    for cell in range(3):
        for scope in range(2):
            all_rows=[x for x in rows if (x['cell'],x['scope'])==(cell,scope)]
            used=[x for x in all_rows if not x['warmup']]
            n=statistics.mean(x['native_ms']/32 for x in used);p=statistics.mean(x['panel_ms']/32 for x in used)
            orders={}
            for first in (0,1):
                selected=[x for x in used if x['first']==first]
                native=statistics.mean(x['native_ms']/32 for x in selected)
                candidate=statistics.mean(x['panel_ms']/32 for x in selected)
                orders[str(first)]=dict(native_ms=native,panel_ms=candidate,
                    latency_change_percent=(candidate/native-1)*100)
            result.append(dict(cell=cell,scope='prepare-plus-consumer' if scope else 'resident-consumer',
                native_ms=n,panel_ms=p,latency_change_percent=(p/n-1)*100,orders=orders,
                favorable_pairs=sum(x['panel_ms']<x['native_ms'] for x in used),measured_pairs=6,
                all_warmup_and_measured_pairs=all_rows))
    return result

def check(root):
    root=Path(root);expected=records();largest=0.0;injected=0
    with gzip.open(root/'arrays.bin.gz','rb') as stream:
        if base.read_exact(stream,8)!=b'LIEHCP01':raise ValueError('Wrong HC panel schema')
        for offset in range(8):
            wanted=(offset,G+offset*8,ELEMENTS+2*(G+offset*8))
            header=struct.unpack('<3Q',base.read_exact(stream,24))
            if header!=wanted:raise ValueError('Missing/reordered raw pack alignment')
            a=base.read_exact(stream,wanted[2]*2);b=base.read_exact(stream,wanted[2]*2)
            panel_pair(a,b,wanted[1],offset)
        for serial,(n,mode,pattern,inject) in enumerate(expected):
            extra=struct.unpack('<3Q',base.read_exact(stream,24))
            ni=n*12+2*G if inject else 0
            if extra!=(int(inject),ni,ELEMENTS+2*G):raise ValueError('Wrong injection/panel extent')
            header=struct.unpack('<8Q',base.read_exact(stream,64))
            nf=n*H+2*G;nq=((n+15)//16)*80*576+2*G
            if header!=(serial,n,mode,pattern,nf,nf,nq,16):raise ValueError('Missing/reordered numerical case')
            values=base.checked_array(stream,nf,4,'f32',n*H)
            base.checked_array(stream,nf,2,'f16',n*H)
            base.checked_array(stream,nq,1,'q8',nq-2*G,unused=bool(mode))
            for witness in range(16):
                index,=struct.unpack('<Q',base.read_exact(stream,8))
                if index!=(witness*104729+serial*193)%(n*H):raise ValueError('Wrong witness coordinate')
                low=struct.unpack('<320e',base.read_exact(stream,K*2))
                up=[struct.unpack('<320e',base.read_exact(stream,K*2)) for _ in range(4)]
                norm=[struct.unpack('<3f',base.read_exact(stream,12)) for _ in range(4)]
                largest=max(largest,base.numerical(values[G+index],low,up,norm,1))
                try:base.numerical(values[G+index]+.125,low,up,norm,1)
                except ValueError:pass
                else:raise ValueError('Corrupt equal-output witness accepted')
            if inject:
                base.checked_array(stream,ni,4,'f32',n*12);injected+=1
            a=base.read_exact(stream,(ELEMENTS+2*G)*2);b=base.read_exact(stream,(ELEMENTS+2*G)*2)
            panel_pair(a,b,G)
        if stream.read(1):raise ValueError('Trailing/duplicate panel records')
    log=[json.loads(line) for line in (root/'fixture.jsonl').read_text().splitlines()]
    raw=[x for x in log if 'raw_pack' in x]
    if raw!=[dict(raw_pack=i,all_65536_patterns=True,coordinates=ELEMENTS,source_immutable=True,guards=True) for i in range(8)]:
        raise ValueError('Raw pack transcript mismatch')
    cases=[x for x in log if 'case' in x]
    if len(cases)!=35:raise ValueError('Missing/extra case transcript')
    for i,(x,(n,mode,p,_)) in enumerate(zip(cases,expected)):
        if x!=dict(case=i,rows=n,mode=mode,pattern=p,full_arrays=3,exact_bits=True):raise ValueError('Numerical transcript mismatch')
    graphs=[x for x in log if 'graph' in x]
    expected_graphs=[(129,0,True,True),(129,1,True,False)]
    for cell in range(3):
        for _bank in range(3):
            for scope in range(2):
                for arm in range(2):expected_graphs.append((2048,1 if cell==2 else 0,bool(scope and arm),cell==1))
    if len(graphs)!=38:raise ValueError('Missing/extra captured graph')
    for serial,(x,(n,kind,pack,inj)) in enumerate(zip(graphs,expected_graphs)):
        arms=2 if serial<2 else 1;nodes=int(pack)+arms*(2 if inj else 1)
        if x!=dict(graph=serial,rows=n,kind=kind,nodes=nodes,pack=pack,injection=inj,exact_functions_arguments_and_edges=True):
            raise ValueError('Graph function/argument/dependency transcript mismatch')
    if log[-1]!=dict(complete=True,records=35,graphs=38,replays=6,timing_pairs=48,retired=True,archive_closed=True,model_inference=False):
        raise ValueError('Incomplete fixture or retirement')
    performance=timings(log)
    with (root/'arrays.bin.gz').open('rb') as f:archive_sha=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(passed=True,model_inference=False,quality_assessed=False,model_performance_claim=False,
        raw_pack_alignments=8,raw_pack_original_elements=8*ELEMENTS,numerical_records=35,
        full_array_pairs=105+injected,original_panel_permutations=43,FP64_witnesses=560,
        FP64_max_absolute_error=largest,changed_input_graph_replays=6,graphs=38,
        timing_pairs=48,measured_pairs=36,performance=performance,archive_sha256=archive_sha)

if __name__=='__main__':
    import sys
    print(json.dumps(check(sys.argv[1]),indent=2))
