# SPDX-License-Identifier: MIT
"""Independent full scalar-Q2 outputs, encoded FP64, graphs and timing review."""
import gzip
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import sys
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('qualified_panel_reader',HERE/'review-q2-weight-panel.py')
pack=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)
io=pack.io
SCHEMA='synapse-lie.q2-panel-native.v1'
ARGV=['./fixture','--qualify','arrays.bin.gz']
STAGE={'fixture','core-case.py','review-q2-panel-native.py','review-q2-weight-panel.py',
       'review-q2-code-reuse.py','q2-array-oracle.py','review-attention-mask-union-run.py',
       'expected-parent.hsaco','expected-candidate.hsaco','expected-carry.hsaco'}
PAYLOAD=330301440
WEIGHT_GUARD=64
WEIGHT_COUNT=PAYLOAD+2*WEIGHT_GUARD
OUT_COUNT=25632
INPUT_COUNT=352
IDS_COUNT=42
RAW_BYTES=16+2*WEIGHT_COUNT+3*52+57*(48+INPUT_COUNT*36+IDS_COUNT*4+OUT_COUNT*8)+672*(48+OUT_COUNT*8)
ROWS=[0,1,15,16,127,128,2558,2559]
SCALARS=[768,2560,3,32,2560,7680,2560,10,1]


def exact(actual,expected):
    assert type(actual)is type(expected)
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for k,v in expected.items():exact(actual[k],v)
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected,strict=True):exact(a,b)
    else:assert actual==expected


def full(a,b,ids=None):
    assert len(a)==len(b)==OUT_COUNT*4 and a==b,'Full output bits differ'
    guard=struct.pack('<f',-83.125)*16
    assert a[:64]==a[-64:]==guard,'Output guard changed'
    values=np.frombuffer(a,dtype='<f4')[16:-16]
    assert np.isfinite(values).all(),'Missing/nonfinite output'
    if ids is not None:
        for slot in range(10):
            if ids[16+slot]<0:assert a[(16+slot*2560)*4:(16+(slot+1)*2560)*4]==b'\0'*(2560*4)


def encoded_value(weight,input_bytes):
    """Full physical768 source coefficients, before any F16 weight rounding."""
    assert len(weight)==252 and len(input_bytes)==24*36
    terms=[]
    for k in range(768):
        local=k%256;off=(k//256)*84
        d,m=struct.unpack_from('<2e',weight,off+80)
        scale=weight[off+local//16]
        code=(weight[off+16+(local//128)*32+local%32]>>(2*((local%128)//32)))&3
        dx=struct.unpack_from('<e',input_bytes,(k//32)*36)[0]
        q=struct.unpack_from('<b',input_bytes,(k//32)*36+4+k%32)[0]
        terms.append((d*(scale&15)*code-m*(scale>>4))*dx*q)
    return math.fsum(terms),math.fsum(abs(v) for v in terms)


def oracle(source,hx,ids,a):
    assert len(hx)==INPUT_COUNT*36 and len(ids)==IDS_COUNT
    maximum=0.
    for slot in range(10):
        expert=ids[16+slot]
        assert -1<=expert<512
        for row in ROWS:
            expected=absolute=0.
            if expert>=0:
                at=WEIGHT_GUARD+(expert*2560+row)*252
                xat=(16+slot*32)*36
                expected,absolute=encoded_value(memoryview(source)[at:at+252],hx[xat:xat+864])
            actual=struct.unpack_from('<f',a,(16+slot*2560+row)*4)[0]
            error=abs(actual-expected)
            assert math.isfinite(error) and error<=absolute*1e-5+1e-7,'Encoded FP64 oracle differs'
            maximum=max(maximum,error)
    return maximum


def timings(rows):
    assert len(rows)==14
    for i,r in enumerate(rows):
        assert set(r)=={'timing_round','warmup','first','calls','conditioning_graphs','native_ms','panel_ms'}
        exact({k:r[k] for k in ('timing_round','warmup','first','calls','conditioning_graphs')},
              dict(timing_round=i,warmup=i<2,first=i%2,calls=192,conditioning_graphs=2))
        for k in ('native_ms','panel_ms'):assert type(r[k])in(int,float) and math.isfinite(r[k]) and r[k]>0
    a=sum(r['native_ms'] for r in rows[2:])/(12*192)
    b=sum(r['panel_ms'] for r in rows[2:])/(12*192)
    return dict(native_ms_per_call=a,panel_ms_per_call=b,latency_delta_percent=100*(b/a-1),
                favorable_pairs=sum(r['panel_ms']<r['native_ms'] for r in rows[2:]),pairs=12,
                order_strata={str(first):dict(native_ms_per_call=sum(r['native_ms'] for r in rows[2:] if r['first']==first)/(6*192),
                    panel_ms_per_call=sum(r['panel_ms'] for r in rows[2:] if r['first']==first)/(6*192)) for first in (0,1)},samples=rows)


def graph(logs,symbols):
    assert set(symbols)=={'parent','candidate','pack'}
    outputs=set();banks={};source=panel=None
    for scope,count in [('refresh',2),('timing-native',48),('timing-panel',48)]:
        nodes=[x for x in logs if x.get('graph_node')==scope]
        assert len(nodes)==count and {r['bank'] for r in nodes}==set(range(count))
        for r in sorted(nodes,key=lambda v:v['bank']):
            io.integer(r['bank'],0,count-1)
            assert set(r)=={'graph_node','bank','arm','symbol','grid','block','dynamic_lds','arguments'}
            arm=r['bank'] if scope=='refresh' else int(scope=='timing-panel')
            exact({k:r[k] for k in ('arm','symbol','grid','block','dynamic_lds')},
                  dict(arm=arm,symbol=symbols['candidate' if arm else 'parent'],grid=[640,1,2],block=[32,8,1],dynamic_lds=0))
            args=r['arguments'];assert type(args)is list and len(args)==14
            for v in args:io.integer(v,0,2**64-1)
            exact(args[4:13],SCALARS);exact(args[13],0)
            for i,n in enumerate([PAYLOAD,11520,40,102400]):
                assert 0<args[i]<=2**64-1-n and args[i]%4==0
                for j,m in enumerate([PAYLOAD,11520,40,102400][:i]):
                    assert args[i]+n<=args[j] or args[j]+m<=args[i],'Borrowed spans overlap'
            if arm:
                panel=args[0] if panel is None else panel;assert args[0]==panel
            else:
                source=args[0] if source is None else source;assert args[0]==source
            assert args[3] not in outputs;outputs.add(args[3])
            key=('refresh' if scope=='refresh' else 'timing',r['bank'] if scope!='refresh' else 0)
            if not arm:banks[key]=args
            else:
                a=banks[key];assert args[1:3]==a[1:3] and args[3]!=a[3]
        edges=[x for x in logs if x.get('graph_edge')==scope]
        n=count+int(scope=='refresh')
        assert len(edges)==n-1 and {(e['from'],e['to']) for e in edges}=={(i,i+1) for i in range(n-1)}
        for e in edges:
            assert set(e)=={'graph_edge','from','to'};io.integer(e['from'],0,n-2);io.integer(e['to'],1,n-1)
        summaries=[x for x in logs if x.get('graph_edges')==scope]
        exact(summaries,[dict(graph_edges=scope,nodes=n,edges=n-1)])
    assert source!=panel and (source+PAYLOAD<=panel or panel+PAYLOAD<=source)
    pack_nodes=[x for x in logs if 'graph_pack' in x]
    exact(pack_nodes,[dict(graph_pack='refresh',symbol=symbols['pack'],grid=[10240,1,1],block=[256,1,1],dynamic_lds=0,source=source,panel=panel)])
    return dict(graphs=3,nodes=99,edges=96,actual_arguments=1374,pack_in_refresh_only=True)


def arrays(path,events):
    rows=[r for r in events if 'array' in r];fp=[r for r in events if 'fp64_witnesses' in r]
    assert len(rows)==len(fp)==57
    patches=[r for r in events if 'source_patch' in r]
    assert len(patches)==3
    references={};results=[];maxima=[]
    def take(f,n):
        raw=f.read(n);assert len(raw)==n,'Truncated retained array';return raw
    with gzip.open(path,'rb') as f:
        exact(take(f,8),b'LIEQ2ND1');exact(struct.unpack('<Q',take(f,8))[0],PAYLOAD)
        source=bytearray(take(f,WEIGHT_COUNT));panel=take(f,WEIGHT_COUNT)
        assert source[:64]==source[-64:]==panel[:64]==panel[-64:]==b'\xa5'*64
        pack.packed_equal(memoryview(source)[64:-64],memoryview(panel)[64:-64],blocks=512*20)
        initial_hash=dict(source_sha256=hashlib.sha256(source).hexdigest(),panel_sha256=hashlib.sha256(panel).hexdigest())
        del panel
        for serial in range(729):
            h=struct.unpack('<6Q',take(f,48))
            if 6<=serial<=8:
                offset=((511*2560+2559)*252+16) if serial==7 else 16
                exact(list(h),[serial,3,offset,4,0,0]);value=take(f,4)
                old=struct.unpack_from('<I',source,64+offset)[0]
                actual=struct.unpack('<I',value)[0];assert actual==old^(0x01010101 if serial==7 else 1)
                exact(patches[serial-6],dict(source_patch=serial,offset=offset,value=actual))
                source[64+offset:68+offset]=value
                h=struct.unpack('<6Q',take(f,48))
            kind=0 if serial<9 else 1 if serial<57 else 2
            bank=serial if serial<9 else serial-9 if serial<57 else (serial-57)%48
            exact(list(h),[serial,kind,bank,OUT_COUNT,INPUT_COUNT if kind<2 else 0,IDS_COUNT if kind<2 else 0])
            hx=take(f,INPUT_COUNT*36) if kind<2 else None
            ids=list(struct.unpack('<42i',take(f,168))) if kind<2 else references[bank][2]
            a,b=take(f,OUT_COUNT*4),take(f,OUT_COUNT*4);full(a,b,ids)
            if kind<2:
                exact(rows[serial],dict(array=serial,kind=kind,bank=bank,values=OUT_COUNT,exact_bits=True,guards=True))
                assert ids[:16]==ids[-16:]==[2**31-1]*16
                maximum=oracle(source,hx,ids,a);maxima.append(maximum)
                exact(fp[serial]['fp64_witnesses'],80)
                assert set(fp[serial])=={'fp64_witnesses','maximum_absolute_error'}
                reported=fp[serial]['maximum_absolute_error']
                assert type(reported)in(int,float) and math.isfinite(reported) and abs(reported-maximum)<=1e-8+maximum*1e-9
                if bank==1 and kind==0:assert a[64:-64]==b'\0'*(25600*4)
                if serial>=6 and serial<9:
                    if serial>6:assert hx!=previous_input and ids!=previous_ids
                    previous_input,previous_ids=hx,ids
                if kind==1:references[bank]=(a,hx,ids)
            else:assert a==references[bank][0],'Timed output differs from reference'
            results.append(dict(serial=serial,kind=kind,bank=bank,sha256=hashlib.sha256(a).hexdigest()))
        assert f.read(1)==b'','Extra retained arrays'
    return dict(full_array_pairs=729,timed_full_array_pairs=672,FP64_witnesses=4560,
        raw_array_uncompressed_bytes=RAW_BYTES,full_pack_pairs=1,source_patches=3,
        FP64_maximum_absolute_error=max(maxima),initial_weight_banks=initial_hash,arrays=results)


def loaded(root,contract):
    report=io.json_file(root,'loaded-codeobjects.json')
    assert set(report)=={'passed','memory_objects_observed','targets'} and report['passed']is True
    io.integer(report['memory_objects_observed'],3,100000)
    assert len(report['targets'])==3
    for role in ('parent','candidate','carry'):
        pin=contract['images'][role]
        expected=io.plain(root,'expected-'+role+'.hsaco',16*1024**2).read_bytes()
        assert len(expected)==pin['bytes'] and hashlib.sha256(expected).hexdigest()==pin['sha256']
        actual=io.plain(root,'loaded-'+role+'-storage.hsaco',64*1024**2).read_bytes()
        assert actual==expected,'Complete loaded image differs'
        exact(next(r for r in report['targets'] if r['name']==role),dict(name=role,expected_prefix_bytes=len(expected),loaded_storage_bytes=len(actual)))
    return dict(complete_loaded_images=3,full_loaded_storage_exact=True)


def check(root,want):
    root=Path(root);p=io.json_file(root,'plan.json')
    assert io.digest(root/'plan.json')==want and p['schema']==SCHEMA
    exact(p['cases'],['fixture']);exact(p['fixture_argv'],ARGV)
    assert set(p['staged_sha256'])==set(p['staged_sizes'])==STAGE
    for n,d in p['staged_sha256'].items():
        f=io.plain(root,n,64*1024**2);assert io.digest(f)==d and f.stat().st_size==p['staged_sizes'][n]
    exact(io.json_file(root,'fixture-exit.json'),dict(actual_exit_code=0,timed_out=False,argv=ARGV))
    assert io.plain(root,'fixture.stderr.log',1024**2,minimum=0).read_bytes()==b''
    events=[io.decode(r) for r in io.plain(root,'fixture.stdout.jsonl',4*1024**2).read_bytes().splitlines()]
    assert len(events)==330
    exact(events[-1],dict(complete=True,retired=True,archive_closed=True,arrays=729,normal_cases=6,changed_graphs=3,timed_arrays=1344,refusals=4))
    contract=p['numerical_contract']
    exact(contract['operator'],'q2-native-panel')
    assert contract['fixture_binary_sha256']==p['staged_sha256']['fixture']
    result=dict(passed=True,plan_sha256=want,**graph(events,p['graph_symbols']),
        **arrays(io.plain(root,'arrays.bin.gz',2*1024**3),events),
        **loaded(root,contract),timing=timings([e for e in events if 'timing_round' in e]),
        actual_GPU_launch_proven=True,exact_bits=True,model_inference=False,
        quality_assessed=False,production_default_changed=False,performance_assessed=False,
        operator_performance_assessed=True,changed_graph_replays=3)
    return result


if __name__=='__main__':
    root=Path(sys.argv[1])
    try:r=check(root,sys.argv[2])
    except BaseException as e:r=dict(passed=False,error=repr(e),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps({k:v for k,v in r.items() if k!='arrays'}))
    raise SystemExit(0 if r['passed'] else 1)
