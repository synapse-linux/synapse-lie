# SPDX-License-Identifier: MIT
"""Independent saved-array, full-row FP64, graph and event-timing review."""
import gzip
import hashlib
import importlib.util
import json
import math
import struct
from pathlib import Path

import numpy as np

M,K,S,G,COUNT=2560,6144,192,128,2816
WCOUNT=M*S+2*G
XCOUNT=S+2*G
RAW_BYTES=8+45*64+21*(WCOUNT*34+XCOUNT*36)+45*COUNT*8
CANARY=struct.pack('<f',-83.125)
WD=np.dtype([('d','<f2'),('q','i1',(32,))])
XD=np.dtype([('ds','<f2',(2,)),('q','i1',(32,))])
assert WD.itemsize==34 and XD.itemsize==36


def exact(a,b,origin):
    assert len(a)==len(b)==COUNT*4,'Array length'
    assert a==b,'Complete output bits differ'
    assert a[:origin*4]==CANARY*origin,'Prefix guard changed'
    assert a[(origin+M)*4:]==CANARY*(COUNT-origin-M),'Suffix guard changed'
    assert np.isfinite(np.frombuffer(a,dtype='<f4')[origin:origin+M]).all(),'Nonfinite output'


def fp64(w,x,a,origin):
    assert len(w)==WCOUNT*34 and len(x)==XCOUNT*36,'Encoded operand span'
    weights=np.frombuffer(w,dtype=WD)
    inputs=np.frombuffer(x,dtype=XD)
    assert np.isfinite(weights['d']).all() and np.isfinite(inputs['ds']).all(),'Nonfinite encoded scale'
    wb=weights[origin:origin+M*S].reshape(M,S)
    xb=inputs[origin:origin+S]
    qw=wb['q'].astype(np.int32)
    qx=xb['q'].astype(np.int32)
    # Integer code products are exact, then original half scales in FP64.
    dot=np.einsum('rbi,bi->rb',qw,qx,dtype=np.int64,optimize=False)
    absolute=np.einsum('rbi,bi->rb',np.abs(qw),np.abs(qx),dtype=np.int64,optimize=False)
    scale=wb['d'].astype(np.float64)*xb['ds'][:,0].astype(np.float64)
    reference=np.sum(dot*scale,axis=1,dtype=np.float64)
    budget=np.sum(absolute*np.abs(scale),axis=1,dtype=np.float64)*1e-5+1e-9
    output=np.frombuffer(a,dtype='<f4')[origin:origin+M].astype(np.float64)
    error=np.abs(output-reference)
    assert np.isfinite(error).all() and (error<=budget).all(),'Full-row FP64 oracle'
    return float(error.max())


def pattern_check(w,x,pattern):
    weights=np.frombuffer(w,dtype=WD)
    inputs=np.frombuffer(x,dtype=XD)
    assert (inputs['ds'][:,1]==0).all(),'Unexpected activation sum field'
    if pattern==1:
        assert (weights['q']==np.array([127 if j%2==0 else -128 for j in range(32)],dtype=np.int8)).all()
        assert (inputs['q']==np.array([127 if j%2 else -128 for j in range(32)],dtype=np.int8)).all()
    elif pattern==2:
        assert (weights['q'][:,[j for j in range(32)if j%5]]==0).all()
        assert (inputs['q']==np.array([127 if j%2 else -127 for j in range(32)],dtype=np.int8)).all()
    elif pattern==3:
        wd=weights['d'].view('<u2');xd=inputs['ds'][:,0].view('<u2')
        assert ((wd>0)&(wd<1024)).all() and ((xd>0)&(xd<1024)).all(),'Missing subnormal scales'
    elif pattern==4:
        assert (weights['d'].view('<u2')==0).all(),'Missing zero scales'
    else:
        assert (weights['q']<0).any() and (weights['q']>0).any(),'Symmetric/trivial weight fixture'
        assert np.unique(weights['d'].view('<u2')).size>1,'Constant weight scales'


def arrays(path):
    refs={};bank_hashes=[];maximum=0;encoded=negative=timed=0;graph_base=previous=None
    consumed=0
    def take(f,n):
        nonlocal consumed
        value=f.read(n);assert len(value)==n,'Short numerical archive';consumed+=n
        return value
    with gzip.open(path,'rb') as f:
        assert take(f,8)==b'LIEQ6144'
        for ordinal in range(45):
            ident,kind,ref,pattern,origin,nw,nx,count=struct.unpack('<8Q',take(f,64))
            assert ident==ordinal and count==COUNT,'Record identity/extent'
            if ordinal<15:
                assert (kind,ref,pattern,origin)==(0,0,ordinal%5,(1,16,128)[ordinal//5])
            elif ordinal<18:
                assert (kind,ref,pattern,origin)==(0,0,ordinal-10,G)
            elif ordinal<21:
                assert (kind,ref,pattern,origin)==(1,ordinal-18,0,G)
            else:
                assert (kind,ref,pattern,origin)==(2,18+(ordinal-21)%3,0,G)
            if kind==2:
                assert nw==nx==0 and ref in refs
            else:
                assert nw==WCOUNT and nx==XCOUNT
            w,x=take(f,nw*34),take(f,nx*36)
            a,b=take(f,count*4),take(f,count*4)
            exact(a,b,origin)
            if kind==2:
                assert a==refs[ref],'Timed output differs from retained reference';timed+=2
            else:
                pattern_check(w,x,pattern)
                maximum=max(maximum,fp64(w,x,a,origin));encoded+=1
                wrong=bytearray(b);wrong[(origin+M//2)*4]^=1
                try:exact(a,wrong,origin)
                except AssertionError:negative+=1
                else:raise AssertionError('One-bit output defect accepted')
                if kind==1:
                    refs[ident]=a;bank_hashes.append(hashlib.sha256(w).hexdigest())
                else:
                    if ordinal==10:graph_base=w,x,a
                    if ordinal>=15:
                        before=graph_base if previous is None else previous
                        assert before is not None and w==before[0],'Graph immutable weights changed'
                        expected=bytearray(before[1]);replay=ordinal-15
                        for i in range(XCOUNT):
                            struct.pack_into('<H',expected,i*36,0x3000+replay*32)
                            for j in range(32):expected[i*36+4+j]=(expected[i*36+4+j]*3+replay+7)&255
                        assert x==expected and a!=before[2],'Graph ignored changed activation'
                        previous=w,x,a
        assert not f.read(1),'Trailing numerical archive data'
    assert consumed==RAW_BYTES and encoded==21 and timed==48 and negative==21
    assert len(refs)==3 and len(set(bank_hashes))==3,'Repeated timing weight banks'
    return dict(full_output_pairs=45,encoded_operand_cases=21,full_rows_FP64_checked=21*M,
        FP64_max_abs=maximum,one_bit_defects_rejected=negative,timed_complete_arrays=timed,
        complete_archive_bytes=consumed,changed_graph_inputs_verified=True)


def graph_contract(logs,symbols):
    assert set(symbols)=={'native','candidate'} and len(set(symbols.values()))==2
    expected={'changed':(2,None),'timing-0':(3,0),'timing-1':(3,1)}
    for field in ('graph_bank','graph_node','graph_edge'):
        assert {x[field] for x in logs if field in x}==set(expected)
    all_banks={};arguments=0
    for label,(count,arm) in expected.items():
        banks=[x for x in logs if x.get('graph_bank')==label]
        nodes=[x for x in logs if x.get('graph_node')==label]
        edges=[x for x in logs if x.get('graph_edge')==label]
        assert len(banks)==len(nodes)==count and len(edges)==count-1
        assert {x['bank'] for x in banks}=={x['bank'] for x in nodes}==set(range(count))
        by_id={x['bank']:x for x in banks};all_banks[label]=by_id
        for b in banks:
            assert set(b)=={'graph_bank','bank','weights','input','output','weight_bytes','input_bytes','output_bytes'}
            assert [b[k] for k in ['weight_bytes','input_bytes','output_bytes']]==[M*S*34,S*36,M*4]
            spans=[(b[k],b[n])for k,n in [('weights','weight_bytes'),('input','input_bytes'),('output','output_bytes')]]
            for i,(p,n)in enumerate(spans):
                assert type(p)is int and 0<p<=2**64-1-n and p%(2 if i==0 else 4)==0
                assert all(p+n<=q or q+qn<=p for q,qn in spans[:i]),'Graph loan aliases'
        for node in nodes:
            assert set(node)=={'graph_node','bank','arm','symbol','grid','block','dynamic_lds','arguments'}
            b=by_id[node['bank']];a=node['bank'] if arm is None else arm
            assert node['arm']==a and node['symbol']==symbols['candidate' if a else 'native']
            assert node['grid']==[M,1,1] and node['block']==[32,1,1] and node['dynamic_lds']==0
            want=[b['weights'],b['input'],b['output']] if a else [b['weights'],0,b['input'],b['output'],K,M,S,1]
            assert node['arguments']==want,'Graph pointer/scalar arguments differ';arguments+=len(want)
        assert all(set(x)=={'graph_edge','from','to'} for x in edges)
        assert {(x['from'],x['to'])for x in edges}=={(i,i+1)for i in range(count-1)}
        if arm is not None:
            for key,size in [('weights','weight_bytes'),('input','input_bytes'),('output','output_bytes')]:
                spans=[(b[key],b[size])for b in banks]
                for i,(p,n)in enumerate(spans):assert all(p+n<=q or q+qn<=p for q,qn in spans[:i]),'Timing banks overlap'
    for i in range(3):
        a=all_banks['timing-0'][i];b=all_banks['timing-1'][i]
        assert a['weights']==b['weights'] and a['input']==b['input']
        assert a['output']+a['output_bytes']<=b['output'] or b['output']+b['output_bytes']<=a['output']
    a,b=all_banks['changed'].values()
    assert a['weights']==b['weights'] and a['input']==b['input'] and a['output']!=b['output']
    assert arguments==44
    return dict(graphs=3,nodes=8,edges=5,explicit_arguments=44,native_arguments=8,candidate_arguments=3)


def timing(logs):
    rows=[x for x in logs if 'timing_round' in x];assert len(rows)==8
    for i,x in enumerate(rows):
        assert set(x)=={'timing_round','warmup','first','calls','conditioning_replays','native_ms','candidate_ms'}
        assert x['timing_round']==i and x['warmup']==(i<2) and x['first']==i%2
        assert x['calls']==96 and x['conditioning_replays']==8
        assert all(type(x[k])in (int,float) and math.isfinite(x[k]) and x[k]>0 for k in ['native_ms','candidate_ms'])
    measured=rows[2:]
    native=sum(x['native_ms'] for x in measured)/(6*96)
    candidate=sum(x['candidate_ms'] for x in measured)/(6*96)
    strata=[]
    for first in [0,1]:
        selected=[x for x in measured if x['first']==first];assert len(selected)==3
        strata.append(dict(first_arm=first,latency_delta_percent=(sum(x['candidate_ms']for x in selected)/sum(x['native_ms']for x in selected)-1)*100))
    return dict(all_pairs=rows,measured_pairs=6,warmup_pairs=2,native_ms_per_call=native,
        candidate_ms_per_call=candidate,latency_delta_percent=(candidate/native-1)*100,
        improving_pairs=sum(x['candidate_ms']<x['native_ms'] for x in measured),order_strata=strata,
        model_throughput_claim=False)


def check(root,want):
    root=Path(root);raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==want
    p=json.loads(raw);assert p['schema']=='synapse-lie.q8-fixed6144-component.v1'
    logs=[json.loads(line)for line in (root/'fixture.stdout.jsonl').read_text().splitlines()]
    assert logs[-1]==dict(complete=True,cases=18,records=45,graph_replays=3,refusals=22,timed_complete_arrays=48,closed=True,archive_closed=True,model_inference=False)
    assert len(logs)==48
    assert all(sum(key in x for key in ['case','graph_bank','graph_node','graph_edge','timing_round','complete'])==1 for x in logs)
    cases=[x for x in logs if 'case'in x];assert len(cases)==18
    for i,x in enumerate(cases):
        assert set(x)=={'case','origin','pattern','changed_graph','fp64_max_abs'}
        assert x['case']==i and x['origin']==((1,16,128)[i//5] if i<15 else G)
        assert x['pattern']==(i%5 if i<15 else i-10) and x['changed_graph']==(i>=15)
        assert type(x['fp64_max_abs'])in (int,float) and math.isfinite(x['fp64_max_abs']) and x['fp64_max_abs']>=0
    # Reuse only the established HSA loaded-image reader, not its K2560 math.
    spec=importlib.util.spec_from_file_location('q8_retained_image_reader',Path(__file__).with_name('review-q8-k-row-pairs.py'))
    image_reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(image_reader)
    out=arrays(root/'arrays.bin.gz')
    out.update(passed=True,graph_contract=graph_contract(logs,p['graph_symbols']),timing=timing(logs),
        loaded_codeobjects=image_reader.loaded(root,p,subdir='.'),
        actual_GPU_launch_proven=True,model_inference=False,model_performance_assessed=False,
        quality_assessed=False,normal_default_changed=False)
    return out
