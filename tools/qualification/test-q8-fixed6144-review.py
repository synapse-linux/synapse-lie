# SPDX-License-Identifier: MIT
"""CPU-only discriminating controls for the actual saved-data reviewer."""
import copy
import gzip
import importlib.util
import json
import struct
import tempfile
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('fixed6144_reader',HERE/'review-q8-fixed6144.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
checks=0


def rejected(call):
    global checks
    try:call()
    except (AssertionError,ValueError,EOFError,KeyError):checks+=1
    else:raise AssertionError('Malformed fixture accepted')


def operands(pattern,origin,salt=0):
    w=np.zeros(r.WCOUNT,dtype=r.WD);x=np.zeros(r.XCOUNT,dtype=r.XD)
    w['d']=np.resize(np.array([.5,1.,-1.,2.],dtype='<f2'),r.WCOUNT)
    w['q'][:]=np.array([-100+j*7 for j in range(32)],dtype=np.int8)
    w['q'][origin:origin+r.M*r.S].reshape(r.M,r.S,32)[:,:,0]=np.arange(r.M,dtype=np.int32)[:,None]%7+salt+1
    x['ds'][:,0]=1.;x['q'][:,0]=1;x['q'][:,1]=-1;x['q'][:,2]=2
    if pattern==1:
        w['q'][:]=np.array([127 if j%2==0 else -128 for j in range(32)],dtype=np.int8)
        x['q'][:]=np.array([127 if j%2 else -128 for j in range(32)],dtype=np.int8)
    elif pattern==2:
        w['q'][:,[j for j in range(32)if j%5]]=0
        x['q'][:]=np.array([127 if j%2 else -127 for j in range(32)],dtype=np.int8)
    elif pattern==3:
        w['d'].view('<u2')[:]=0x0200;x['ds'][:,0].view('<u2')[:]=0x0100
    elif pattern==4:w['d']=0
    return w,x


def output(w,x,origin):
    wb=w[origin:origin+r.M*r.S].reshape(r.M,r.S);xb=x[origin:origin+r.S]
    dot=np.einsum('rbi,bi->rb',wb['q'].astype(np.int32),xb['q'].astype(np.int32),dtype=np.int64,optimize=False)
    value=np.sum(dot*wb['d'].astype(np.float64)*xb['ds'][:,0].astype(np.float64),axis=1)
    a=np.full(r.COUNT,-83.125,dtype='<f4');a[origin:origin+r.M]=value
    return a.tobytes()


def write_record(f,ident,kind,ref,pattern,origin,w,x,a):
    raww=w.tobytes() if w is not None else b'';rawx=x.tobytes() if x is not None else b''
    f.write(struct.pack('<8Q',ident,kind,ref,pattern,origin,len(raww)//34,len(rawx)//36,r.COUNT))
    f.write(raww);f.write(rawx);f.write(a);f.write(a)


with tempfile.TemporaryDirectory(prefix='lie-fixed6144-reader-',dir='/tmp') as temporary:
    path=Path(temporary)/'arrays.gz';base=None;ident=0
    with gzip.open(path,'wb',compresslevel=1)as f:
        f.write(b'LIEQ6144')
        for origin in [1,16,128]:
            for pattern in range(5):
                w,x=operands(pattern,origin);a=output(w,x,origin)
                write_record(f,ident,0,0,pattern,origin,w,x,a)
                if ident==10:base=w.copy(),x.copy()
                ident+=1
        w,x=base
        for replay in range(3):
            x['q']=(x['q'].astype(np.int32)*3+replay+7).astype(np.int8)
            x['ds'][:,0].view('<u2')[:]=0x3000+replay*32
            a=output(w,x,r.G);write_record(f,ident,0,0,5+replay,r.G,w,x,a);ident+=1
        refs=[]
        for bank in range(3):
            w,x=operands(0,r.G,bank);a=output(w,x,r.G);refs.append((ident,a))
            write_record(f,ident,1,bank,0,r.G,w,x,a);ident+=1
        for round_id in range(8):
            for ref,a in refs:write_record(f,ident,2,ref,0,r.G,None,None,a);ident+=1
    assert ident==45
    result=r.arrays(path);assert result['full_output_pairs']==45 and result['full_rows_FP64_checked']==53760
    w,x=operands(0,r.G);a=output(w,x,r.G)
    wrong=bytearray(a);wrong[(r.G+r.M//2)*4]^=1
    rejected(lambda:r.exact(a,wrong,r.G))
    wrong=bytearray(a);wrong[0]^=1;rejected(lambda:r.exact(wrong,wrong,r.G))
    wrong=bytearray(a);struct.pack_into('<f',wrong,r.G*4,float('nan'));rejected(lambda:r.exact(wrong,wrong,r.G))
    wrong=bytearray(a);struct.pack_into('<f',wrong,r.G*4,1e30)
    rejected(lambda:r.fp64(w.tobytes(),x.tobytes(),wrong,r.G))
    rejected(lambda:r.pattern_check(w.tobytes(),x.tobytes(),3))
    # A missing final complete output partner must fail after all earlier records.
    short=Path(temporary)/'short.gz'
    with gzip.open(path,'rb')as source,gzip.open(short,'wb',compresslevel=1)as out:
        remaining=r.RAW_BYTES-4
        while remaining:
            chunk=source.read(min(1<<20,remaining));assert chunk
            out.write(chunk);remaining-=len(chunk)
    rejected(lambda:r.arrays(short))

timings=[dict(timing_round=i,warmup=i<2,first=i%2,calls=96,conditioning_replays=8,native_ms=10+i*.01,candidate_ms=9+i*.01)for i in range(8)]
assert r.timing(timings)['measured_pairs']==6
for field,value in [('calls',95),('warmup',False),('first',1),('conditioning_replays',0),('native_ms',0),('candidate_ms',float('nan'))]:
    wrong=copy.deepcopy(timings);wrong[0][field]=value;rejected(lambda:r.timing(wrong))
rejected(lambda:r.timing(timings[:-1]))
symbols=dict(native='actual-native-placeholder',candidate='actual-private-placeholder')
logs=[]
for label,count,arm in [('changed',2,None),('timing-0',3,0),('timing-1',3,1)]:
    for i in range(count):
        a=i if arm is None else arm
        bank=0 if arm is None else i+1
        wptr=0x10000000+bank*0x2000000;xptr=0x30000000+bank*0x10000
        yptr=0x40000000+bank*0x20000+a*0x10000
        b=dict(graph_bank=label,bank=i,weights=wptr,input=xptr,output=yptr,weight_bytes=r.M*r.S*34,input_bytes=r.S*36,output_bytes=r.M*4)
        logs.append(b)
        args=[wptr,xptr,yptr]if a else[wptr,0,xptr,yptr,r.K,r.M,r.S,1]
        logs.append(dict(graph_node=label,bank=i,arm=a,symbol=symbols['candidate'if a else'native'],grid=[r.M,1,1],block=[32,1,1],dynamic_lds=0,arguments=args))
    logs.extend(dict(graph_edge=label,**{'from':i,'to':i+1})for i in range(count-1))
assert r.graph_contract(logs,symbols)['explicit_arguments']==44
node=next(i for i,x in enumerate(logs)if 'graph_node'in x)
for field,value in [('symbol',symbols['candidate']),('grid',[1280,1,1]),('block',[64,1,1]),('dynamic_lds',4),('arguments',[1,2,3])]:
    wrong=copy.deepcopy(logs);wrong[node][field]=value;rejected(lambda:r.graph_contract(wrong,symbols))
wrong=copy.deepcopy(logs);wrong.pop();rejected(lambda:r.graph_contract(wrong,symbols))
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,full_synthetic_record_pairs=45,
    synthetic_full_rows_FP64=53760,negative_controls=checks,actual_model_inference=False)))
