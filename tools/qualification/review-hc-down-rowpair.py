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

M,K,G,COUNT,BANKS=320,10240,128,576,16
WCOUNT=M*K+2*G
XCOUNT=K+2*G
RECORDS=162
ENCODED=34
RAW_BYTES=8+RECORDS*64+ENCODED*(WCOUNT*2+XCOUNT*4)+RECORDS*COUNT*8
CANARY=struct.pack('<f',-83.125)


def exact(a,b,origin):
    assert len(a)==len(b)==COUNT*4,'Array length'
    assert a==b,'Complete output bits differ'
    assert a[:origin*4]==CANARY*origin,'Prefix guard changed'
    assert a[(origin+M)*4:]==CANARY*(COUNT-origin-M),'Suffix guard changed'
    assert np.isfinite(np.frombuffer(a,dtype='<f4')[origin:origin+M]).all(),'Nonfinite output'


def fp64(w,x,a,origin):
    assert len(w)==WCOUNT*2 and len(x)==XCOUNT*4,'Original operand span'
    weights=np.frombuffer(w,dtype='<f2')
    inputs=np.frombuffer(x,dtype='<f4')
    assert np.isfinite(weights).all() and np.isfinite(inputs).all(),'Nonfinite operand'
    wb=weights[origin:origin+M*K].reshape(M,K).astype(np.float64)
    xb=inputs[origin:origin+K].astype(np.float64)
    reference=np.einsum('rk,k->r',wb,xb,dtype=np.float64,optimize=False)
    magnitude=np.einsum('rk,k->r',np.abs(wb),np.abs(xb),dtype=np.float64,optimize=False)
    output=np.frombuffer(a,dtype='<f4')[origin:origin+M].astype(np.float64)
    error=np.abs(output-reference)
    assert np.isfinite(error).all() and (error<=magnitude*1e-5+1e-9).all(),'Full-row FP64 oracle'
    return float(error.max())


def pattern_check(w,x,pattern):
    bits=np.frombuffer(w,dtype='<u2');inputs=np.frombuffer(x,dtype='<f4')
    assert np.isfinite(bits.view('<f2')).all() and np.isfinite(inputs).all()
    if pattern==1:
        assert (bits[::2]==0x7bff).all() and (bits[1::2]==0xfbff).all()
        assert (inputs[::2]==1024).all() and (inputs[1::2]==-1024).all()
    elif pattern==2:
        for residue in range(1,5):assert (bits[residue::5]==0).all()
        assert (inputs[::2]==1).all() and (inputs[1::2]==-1).all()
    elif pattern==3:
        magnitude=bits&0x7fff
        assert ((magnitude>0)&(magnitude<1024)).all(),'Missing half subnormals'
    elif pattern==4:
        assert (bits==0).all(),'Missing zero weights'
    else:
        assert (bits&0x8000).any() and ((bits&0x8000)==0).any(),'Trivial sign fixture'
        assert (bits!=bits[0]).any() and (inputs!=inputs[0]).any(),'Constant fixture'


def arrays(path):
    refs={};bank_hashes=[];maximum=0;encoded=negative=timed=0;graph_base=previous=None
    consumed=0
    def take(f,n):
        nonlocal consumed
        value=f.read(n);assert len(value)==n,'Short numerical archive';consumed+=n
        return value
    with gzip.open(path,'rb') as f:
        assert take(f,8)==b'LIEHCDRP'
        for ordinal in range(RECORDS):
            ident,kind,ref,pattern,origin,nw,nx,count=struct.unpack('<8Q',take(f,64))
            assert ident==ordinal and count==COUNT,'Record identity/extent'
            if ordinal<15:
                assert (kind,ref,pattern,origin)==(0,0,ordinal%5,(1,16,128)[ordinal//5])
            elif ordinal<18:
                assert (kind,ref,pattern,origin)==(0,0,ordinal-10,G)
            elif ordinal<34:
                assert (kind,ref,pattern,origin)==(1,ordinal-18,0,G)
            else:
                assert (kind,ref,pattern,origin)==(2,18+(ordinal-34)%BANKS,0,G)
            if kind==2:
                assert nw==nx==0 and ref in refs
            else:
                assert nw==WCOUNT and nx==XCOUNT
            w,x=take(f,nw*2),take(f,nx*4)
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
                        replay=ordinal-15
                        expected=(np.frombuffer(before[1],dtype='<f4')*np.float32(0.5)+np.float32((replay+1)*0.125)).astype('<f4').tobytes()
                        assert x==expected and a!=before[2],'Graph ignored changed activation'
                        previous=w,x,a
        assert not f.read(1),'Trailing numerical archive data'
    assert consumed==RAW_BYTES and encoded==ENCODED and timed==256 and negative==ENCODED
    assert len(refs)==BANKS and len(set(bank_hashes))==BANKS,'Repeated timing weight banks'
    return dict(full_output_pairs=RECORDS,encoded_operand_cases=ENCODED,full_rows_FP64_checked=ENCODED*M,
        FP64_max_abs=maximum,one_bit_defects_rejected=negative,timed_complete_arrays=timed,
        complete_archive_bytes=consumed,changed_graph_inputs_verified=True)


def graph_contract(logs,symbols):
    assert set(symbols)=={'native','candidate'} and len(set(symbols.values()))==2
    expected={'changed':(2,None),'timing-0':(BANKS,0),'timing-1':(BANKS,1)}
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
            assert [b[k] for k in ['weight_bytes','input_bytes','output_bytes']]==[M*K*2,K*4,M*4]
            spans=[(b[k],b[n])for k,n in [('weights','weight_bytes'),('input','input_bytes'),('output','output_bytes')]]
            for i,(p,n)in enumerate(spans):
                assert type(p)is int and 0<p<=2**64-1-n and p%(2 if i==0 else 4)==0
                assert all(p+n<=q or q+qn<=p for q,qn in spans[:i]),'Graph loan aliases'
        for node in nodes:
            assert set(node)=={'graph_node','bank','arm','symbol','grid','block','dynamic_lds','arguments'}
            b=by_id[node['bank']];a=node['bank'] if arm is None else arm
            assert node['arm']==a and node['symbol']==symbols['candidate' if a else 'native']
            assert node['grid']==[M//2 if a else M,1,1] and node['block']==[512,1,1] and node['dynamic_lds']==0
            want=[b['weights'],b['input'],b['output']]
            assert node['arguments']==want,'Graph pointer/scalar arguments differ';arguments+=len(want)
        assert all(set(x)=={'graph_edge','from','to'} for x in edges)
        assert {(x['from'],x['to'])for x in edges}=={(i,i+1)for i in range(count-1)}
        if arm is not None:
            for key,size in [('weights','weight_bytes'),('input','input_bytes'),('output','output_bytes')]:
                spans=[(b[key],b[size])for b in banks]
                for i,(p,n)in enumerate(spans):assert all(p+n<=q or q+qn<=p for q,qn in spans[:i]),'Timing banks overlap'
    for i in range(BANKS):
        a=all_banks['timing-0'][i];b=all_banks['timing-1'][i]
        assert a['weights']==b['weights'] and a['input']==b['input']
        assert a['output']+a['output_bytes']<=b['output'] or b['output']+b['output_bytes']<=a['output']
    a,b=all_banks['changed'].values()
    assert a['weights']==b['weights'] and a['input']==b['input'] and a['output']!=b['output']
    assert arguments==102
    return dict(graphs=3,nodes=34,edges=31,explicit_arguments=102,native_arguments=3,candidate_arguments=3)


def timing(logs):
    rows=[x for x in logs if 'timing_round' in x];assert len(rows)==8
    for i,x in enumerate(rows):
        assert set(x)=={'timing_round','warmup','first','calls','conditioning_replays','native_ms','candidate_ms'}
        assert type(x['warmup'])is bool and x['warmup']==(i<2)
        assert all(type(x[key])is int for key in ('timing_round','first','calls','conditioning_replays'))
        assert x['timing_round']==i and x['first']==i%2
        assert x['calls']==192 and x['conditioning_replays']==128
        assert all(type(x[k])in (int,float) and math.isfinite(x[k]) and x[k]>0 for k in ['native_ms','candidate_ms'])
    measured=rows[2:]
    native=sum(x['native_ms'] for x in measured)/(6*192)
    candidate=sum(x['candidate_ms'] for x in measured)/(6*192)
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
    p=json.loads(raw);assert p['schema']=='synapse-lie.hc-down-rowpair-component.v1'
    logs=[json.loads(line)for line in (root/'fixture.stdout.jsonl').read_text().splitlines()]
    assert logs[-1]==dict(complete=True,cases=18,records=162,graph_replays=3,refusals=22,timed_complete_arrays=256,closed=True,archive_closed=True,model_inference=False)
    assert len(logs)==126
    assert all(sum(key in x for key in ['case','graph_bank','graph_node','graph_edge','timing_round','complete'])==1 for x in logs)
    cases=[x for x in logs if 'case'in x];assert len(cases)==18
    for i,x in enumerate(cases):
        assert set(x)=={'case','origin','pattern','changed_graph','fp64_max_abs'}
        assert x['case']==i and x['origin']==((1,16,128)[i//5] if i<15 else G)
        assert x['pattern']==(i%5 if i<15 else i-10) and x['changed_graph']==(i>=15)
        assert type(x['fp64_max_abs'])in (int,float) and math.isfinite(x['fp64_max_abs']) and x['fp64_max_abs']>=0
    # Reuse only the established HSA loaded-image reader; the F16 oracle above is independent.
    spec=importlib.util.spec_from_file_location('q8_retained_image_reader',Path(__file__).with_name('review-q8-k-row-pairs.py'))
    image_reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(image_reader)
    out=arrays(root/'arrays.bin.gz')
    out.update(passed=True,graph_contract=graph_contract(logs,p['graph_symbols']),timing=timing(logs),
        loaded_codeobjects=image_reader.loaded(root,p,subdir='.'),
        actual_GPU_launch_proven=True,model_inference=False,model_performance_assessed=False,
        quality_assessed=False,normal_default_changed=False)
    return out
