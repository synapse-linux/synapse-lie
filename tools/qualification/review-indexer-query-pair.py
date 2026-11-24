#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Full saved-array causal score/top-k review; no GPU/model execution."""
from array import array
import ctypes
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
G=16
POISON=b'\xa5'*4
QGUARD=struct.pack('<f',-83.125)*G
KGUARD=b'\x55\x35'*G
LIBM=ctypes.CDLL('libm.so.6')
LIBM.fmaf.argtypes=[ctypes.c_float]*3
LIBM.fmaf.restype=ctypes.c_float


def demand(value,message):
    if not value:raise ValueError(message)


def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]


def u32(data):
    values=array('I');values.frombytes(data)
    if sys.byteorder!='little':values.byteswap()
    return values


def score(q,k,t,b):
    total=0.;real=0.;absolute=0.
    for h in range(4):
        partial=[];terms=[]
        for lane in range(32):
            dot=0.
            for j in range(4):
                dim=lane+j*32
                x=struct.unpack_from('<f',q,(G+(t*4+h)*128+dim)*4)[0]
                y=struct.unpack_from('<e',k,(G+b*128+dim)*2)[0]
                demand(math.isfinite(x)and math.isfinite(y),'Nonfinite witness input')
                dot=float(LIBM.fmaf(x,y,dot));terms.append(x*y)
            partial.append(dot)
        for delta in (16,8,4,2,1):
            for lane in range(delta):partial[lane]=f32(partial[lane]+partial[lane+delta])
        total=f32(total+max(partial[0],0.))
        real+=max(math.fsum(terms),0.);absolute+=math.fsum(map(abs,terms))
    return total,real,absolute


def rank_words(bits,budget,words):
    # Nonnegative F32 order is unsigned bit order; encode lowest-index ties.
    ranked=sorted(((0x7fffffff-int(v))<<32)|i for i,v in enumerate(bits))
    result=[0]*words
    for item in ranked[:budget]:
        index=item&0xffffffff;result[index//32]|=1<<(index%32)
    return result


def validate(h,q,k,sa,sb,ma,mb):
    n,blocks,words=h['rows'],h['blocks'],h['words']
    demand(2<=n<=1024 and 0<blocks<=65600 and words==(blocks+31)//32,'Shape bounds')
    demand(1<=h['ratio']<=16 and 0<h['budget']<=blocks,'Ratio/budget')
    demand(len(q)==(n*512+2*G)*4 and len(k)==(blocks*128+2*G)*2,'Input spans')
    demand(q[:G*4]==q[-G*4:]==QGUARD and k[:G*2]==k[-G*2:]==KGUARD,'Input guard')
    qbits=u32(q[G*4:-G*4]);keybits=array('H');keybits.frombytes(k[G*2:-G*2])
    if sys.byteorder!='little':keybits.byteswap()
    demand(all((v&0x7f800000)!=0x7f800000 for v in qbits),'Nonfinite query')
    demand(all((v&0x7c00)!=0x7c00 for v in keybits),'Nonfinite pooled key')
    if h.get('pattern')==0:
        demand(len(set(qbits[:512]))>400,'Query mantissas do not discriminate rounding/permutation')
        demand(keybits[:128]!=keybits[128:256],'Keys do not discriminate row permutation')
    demand(len(sa)==len(sb)==(n*blocks+2*G)*4 and sa==sb,'Full score parity/shape')
    demand(len(ma)==len(mb)==(n*words+2*G)*4 and ma==mb,'Full mask parity/shape')
    demand(sa[:G*4]==sa[-G*4:]==POISON*G and ma[:G*4]==ma[-G*4:]==POISON*G,'Output guard')
    max_error=0.;witnesses=0;ranked_scores=0
    for t in range(n):
        live=(h['start']+h['first']+t+1)//h['ratio']
        demand(live<=blocks,'Causal capacity exceeded')
        begin=(G+t*blocks)*4;mask=u32(ma[(G+t*words)*4:(G+(t+1)*words)*4])
        if live<=h['budget']:
            demand(sa[begin:begin+blocks*4]==POISON*blocks,'Bypassed scores changed')
            demand(list(mask)==[0xffffffff]*words,'Bypass mask differs')
            continue
        row=u32(sa[begin:begin+live*4])
        demand(all(v<0x7f800000 for v in row),'Nonfinite/negative/unwritten required score')
        demand(sa[begin+live*4:begin+blocks*4]==POISON*(blocks-live),'Inactive scores changed')
        demand(list(mask)==rank_words(row,h['budget'],words),'Independent stable top-k mask differs')
        ranked_scores+=live
        if t in {0,n//2,n-1}:
            for b in sorted({0,1,min(live-1,511),live-1}):
                expected,real,absolute=score(q,k,t,b)
                demand(row[b]==struct.unpack('<I',struct.pack('<f',expected))[0],'Independent F32 tree differs')
                error=abs(expected-real);max_error=max(max_error,error)
                demand(math.isfinite(error)and error<=absolute*1e-5+abs(real)*2e-6+1e-7,'FP64 score witness')
                witnesses+=1
    return dict(score_rows=n,ranked_live_scores=ranked_scores,F32_FP64_witnesses=witnesses,FP64_max_abs=max_error)


def take(f,n):
    demand(0<=n<=300_000_000,'Bounded archive read')
    data=f.read(n);demand(len(data)==n,'Short archive');return data


def paired(f,n):
    a,b=bytearray(),bytearray()
    for at in range(0,n,16384):
        size=min(16384,n-at);a.extend(take(f,size));b.extend(take(f,size))
    return bytes(a),bytes(b)


def log_check(logs):
    demand(logs[-1]==dict(complete=True,records=154,graph_replays=3,timing_pairs=42,timed_full_array_comparisons=504,retired=True,archive_closed=True,model_inference=False),'Completion contract')
    graph=[v for v in logs if 'graph_contract'in v]
    demand(graph==[dict(graph_contract=True,native_score_blocks=513,pair_score_blocks=257,mark_functions=1,nodes=4)],'Actual graph contract')
    timing_graphs=[v for v in logs if 'timing_graph_contract'in v]
    demand(timing_graphs==[dict(timing_graph_contract=True,depth=d,nodes_per_arm=6,native_score_x=512,candidate_score_x=256,score_y=257,threads=256,same_mark=True)for d in (8192,32768,131072)],'Actual timing graph selection')
    records=[v for v in logs if 'record'in v];demand(len(records)==28,'Full record count')
    for v in records:demand(v['exact']and v['guards']and v['immutable'],'Record incomplete')
    timings=[v for v in logs if 'timing_round'in v]
    demand(len(timings)==42 and len(logs)==75,'Transcript count')
    for index,t in enumerate(timings):
        depth=(8192,32768,131072)[index//14];i=index%14
        demand((t['depth'],t['timing_round'],t['warmup'],t['first'],t['calls'])==(depth,i,i<2,i%2,12),'Frozen timing order')
        demand(all(math.isfinite(t[k])and t[k]>0 for k in ['control_ms','candidate_ms']),'Invalid event timing')
    return records,timings


def check(root,expected_sha):
    raw=(root/'plan.json').read_bytes();demand(hashlib.sha256(raw).hexdigest()==expected_sha,'Frozen plan hash')
    p=json.loads(raw);demand(p['schema']=='synapse-lie.indexer-query-pair-component.v1'and p['cases']==['fixture'],'Frozen scope')
    loaded=json.loads((root/'loaded-codeobjects.json').read_text())
    demand(loaded['passed']and len(loaded['targets'])==2,'Loaded-code identity missing')
    loaded_roles={}
    for name in ('parent','candidate'):
        target=next(x for x in loaded['targets']if x['name']==name)
        expected=(root/('expected-'+name+'.hsaco')).read_bytes()
        storage=(root/('loaded-'+name+'-storage.hsaco')).read_bytes()
        demand(len(expected)==target['expected_prefix_bytes']and len(storage)==target['loaded_storage_bytes']and storage[:len(expected)]==expected,'Loaded code does not bind frozen image')
        loaded_roles[name]=dict(expected_sha256=hashlib.sha256(expected).hexdigest(),loaded_storage_sha256=hashlib.sha256(storage).hexdigest(),loaded_storage_bytes=len(storage))
    demand(json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0,'Fixture exit')
    logs=[json.loads(v)for v in (root/'fixture.jsonl').read_text().splitlines()];record_logs,timings=log_check(logs)
    specs=p['numeric_cases'];demand(len(specs)==16,'Case count')
    expected=[]
    for s in specs:expected.append(('case',tuple(s),0))
    for replay,start in enumerate([130559,126463,122367]):expected.append(('graph',(513,start,0,4,512,65600,0),replay))
    for depth in (8192,32768,131072):
        ids=[]
        for bank in range(3):ids.append(len(expected));expected.append(('reference',(512,depth-512,0,4,512,65600,0),bank))
        for _ in range(14):
            for ident in ids:expected.append(('timed-reference',(512,depth-512,0,4,512,65600,0),ident))
    demand(len(expected)==154,'Expected logical record count')
    refs={};numeric=0;timed=0;ranked=0;witnesses=0;error=0.;compared=0;log_index=0
    with gzip.open(root/'arrays.bin.gz','rb')as f:
        demand(take(f,8)==b'LIEIXP01','Archive identity')
        for ident,(kind,spec,ref) in enumerate(expected):
            size=struct.unpack('<Q',take(f,8))[0];demand(0<size<=4096,'Header bound');h=json.loads(take(f,size))
            n,start,first,ratio,budget,blocks,pattern=spec;words=(blocks+31)//32
            want=dict(record=ident,kind=kind,reference=ref,rows=n,start=start,first=first,ratio=ratio,budget=budget,blocks=blocks,words=words,pattern=pattern,query_count=n*512+2*G,key_count=blocks*128+2*G,score_count=n*blocks+2*G,mask_count=n*words+2*G)
            demand(h==want,'Logical record header/order')
            if kind=='timed-reference':
                demand(ref in refs and refs[ref]['rows']==n and refs[ref]['start']==start,'Timed reference binding');timed+=4
                continue
            q=take(f,h['query_count']*4);k=take(f,h['key_count']*2)
            sa,sb=paired(f,h['score_count']*4);ma,mb=paired(f,h['mask_count']*4)
            result=validate(h,q,k,sa,sb,ma,mb);numeric+=1;ranked+=result['ranked_live_scores'];witnesses+=result['F32_FP64_witnesses'];error=max(error,result['FP64_max_abs']);compared+=len(sa)+len(ma)
            demand(record_logs[log_index]==dict(record=ident,kind=kind,rows=n,exact=True,guards=True,immutable=True),'Array/transcript binding');log_index+=1
            if kind=='reference':refs[ident]=dict(rows=n,start=start,score_sha256=hashlib.sha256(sa).hexdigest(),mask_sha256=hashlib.sha256(ma).hexdigest())
        demand(not f.read(1),'Trailing archive')
    demand(numeric==28 and timed==504 and len(refs)==9,'Full result counts')
    results=[]
    for depth in (8192,32768,131072):
        rows=[v for v in timings if v['depth']==depth];measured=rows[2:]
        a=sum(v['control_ms']for v in measured)/(12*12);b=sum(v['candidate_ms']for v in measured)/(12*12)
        results.append(dict(context=depth,control_ms_per_operator=a,candidate_ms_per_operator=b,latency_delta_percent=(b/a-1)*100,favorable_pairs=sum(v['candidate_ms']<v['control_ms']for v in measured),measured_pairs=12,pairs=rows,model_throughput_claim=False))
    return dict(passed=True,exact_score_mask_bits=True,full_array_pairs=56,encoded_operand_records=28,mask_rows_checked=sum(v['rows']for v in record_logs),ranked_live_scores=ranked,F32_FP64_witnesses=witnesses,FP64_max_abs=error,compared_parent_bytes=compared,timed_full_array_comparisons=504,timed_lossless_reference_records=126,references={str(k):v for k,v in refs.items()},loaded_codeobjects=loaded_roles,timing=results,model_inference=False,quality_assessed=False)
