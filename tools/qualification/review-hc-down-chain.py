# SPDX-License-Identifier: MIT
"""Independent full-array F16 HC complete-chain review; no model or GPU execution."""
import gzip,hashlib,json,math,struct
G=16;M=320;K=10240;COUNT=2049*M+2*G;CANARY=struct.pack('<f',-83.125)

def exact(a,b,n):
 assert len(a)==len(b)==COUNT*4,'Array length'
 assert a==b,'Complete parent/candidate bits differ'
 assert a[:G*4]==CANARY*G and a[(G+n*M)*4:]==CANARY*(COUNT-G-n*M),'Guard/inactive write'
 assert all(math.isfinite(v[0]) for v in struct.iter_unpack('<f',a[G*4:(G+n*M)*4])),'Nonfinite output'
 assert all(v[0]!=CANARY for v in struct.iter_unpack('<4s',a[G*4:(G+n*M)*4])),'Unwritten output'

def witness(w,x,a,n):
 assert len(w)==(M*K+2*G)*2 and len(x)==(n*K+2*G)*2,'Operand span'
 maximum=0
 for t in [0,n//2,n-1]:
  xv=struct.unpack_from('<10240e',x,(G+t*K)*2)
  for row in [0,1,M//2,M-1]:
   wv=struct.unpack_from('<10240e',w,(G+row*K)*2)
   assert all(math.isfinite(i) for i in xv+wv),'Nonfinite fixture operand'
   terms=[i*j for i,j in zip(wv,xv)];raw=math.fsum(terms);absolute=math.fsum(abs(t) for t in terms);scaled=raw*0.25;reference=scaled/(1+math.exp(-scaled)) if scaled>-700 else 0.0
   value=struct.unpack_from('<f',a,(G+t*M+row)*4)[0];error=abs(value-reference);maximum=max(maximum,error)
   assert math.isfinite(error) and error<=1.1*0.25*(absolute*1e-5+1e-7)+abs(reference)*2e-6,'FP64 witness'
 return maximum

def half_exact(a,b,h,hb,n,round_check=True):
 assert len(h)==len(hb)==COUNT*2,'Half array length'
 assert h==hb,'Complete half arrays differ'
 assert h[:G*2]==b'\x55\x7e'*G and h[(G+n*M)*2:]==b'\x55\x7e'*(COUNT-G-n*M),'Half guard/inactive write'
 if round_check:
  for i in range(G,G+n*M):
   f=struct.unpack_from('<f',a,i*4)[0]
   assert h[i*2:i*2+2]==struct.pack('<e',f),'Half narrowing differs from independently rounded F32'

def zero_pair(a,h,n):
 assert all(v[0]&0x7fffffff==0 for v in struct.iter_unpack('<I',a[G*4:(G+n*M)*4])),'Nonzero zero-input F32 output'
 assert all(v[0]&0x7fff==0 for v in struct.iter_unpack('<H',h[G*2:(G+n*M)*2])),'Nonzero zero-input half output'

def log_check(logs,parent_kernels=3):
 assert logs[-1]==dict(complete=True,cases=15,records=60,graph_replays=3,refusals=18,timed_complete_arrays=168,closed=True,archive_closed=True,performance_assessed=True)
 rows=[96,97,127,128,1023,1024,2047,2048,2049,96,96,96,2048,2048,2048]
 cases=[v for v in logs if 'case' in v]
 assert len(cases)==15
 for i,v in enumerate(cases):assert v==dict(case=i,rows=rows[i],graph=i>=12,exact_bits=True,guards=True,inputs_unchanged=True)
 assert parent_kernels in (1,3)
 assert [v for v in logs if 'dispatch_graph' in v]==[dict(dispatch_graph=True,parent_kernels=parent_kernels,candidate_kernels=1,distinct_projection_functions=2)]
 times=[v for v in logs if 'timing_round' in v];assert len(times)==14
 for i,v in enumerate(times):
  assert v['timing_round']==i and v['warmup']==(i<2) and v['first']==i%2 and v['calls']==48
  assert all(math.isfinite(v[k])and v[k]>0 for k in ('parent_ms','fused_ms'))
 assert len(logs)==31
 return rows,times

def check(root,expected_sha,*,schema='synapse-lie.hc-down-chain-component.v1',parent_kernels=3):
 raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_sha
 assert (schema,parent_kernels) in [('synapse-lie.hc-down-chain-component.v1',3),('synapse-lie.hc-down-retire-component.v1',1),('synapse-lie.hc-down-tile-component.v1',1),('synapse-lie.hc-down-stage-component.v1',1)]
 p=json.loads(raw);assert p['schema']==schema and p['cases']==['fixture'] and p['performance_assessed'] and p['array_encoding']=='hc-chain-typed-v1'
 assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
 logs=[json.loads(v) for v in (root/'fixture.jsonl').read_text().splitlines()]
 case_rows,rows=log_check(logs,parent_kernels)
 refs={};normal=0;timed=0;rejections=0;fp64=0;maxerror=0;compared=0
 def take(f,n):
  v=f.read(n);assert len(v)==n,'Short archive';return v
 with gzip.open(root/'arrays.bin.gz','rb') as f:
  assert take(f,8)==b'LIEHCX01'
  for ident in range(60):
   i,n,kind,ref,nw,nx,count,flags=struct.unpack('<8Q',take(f,64))
   assert i==ident and flags==1 and count==COUNT and kind in [0,1,2]
   if kind==2:
    assert nw==nx==0 and ref in refs and n==2048
    w=x=None
   else:
    assert nw==M*K+2*G and nx==n*K+2*G
    w=take(f,nw*2);x=take(f,nx*2)
   a=take(f,count*4);b=take(f,count*4);h=take(f,count*2);hb=take(f,count*2);exact(a,b,n);half_exact(a,b,h,hb,n,kind!=2);compared+=len(a)+len(h)
   if parent_kernels==1 and ident==10:
    assert kind==0 and n==96 and w==bytes(len(w)) and x==bytes(len(x)),'Wrong zero-input case'
    zero_pair(a,h,n)
   if kind==2:
    assert(a,h)==refs[ref],'Timed output differs from encoded-operand reference';timed+=4
   else:
    maxerror=max(maxerror,witness(w,x,a,n));fp64+=12
    wrong=bytearray(b);wrong[G*4]^=1
    try:exact(a,wrong,n)
    except AssertionError:rejections+=1
    else:raise AssertionError('One-bit defect accepted')
    wrong_half=bytearray(hb);wrong_half[G*2]^=1
    try:half_exact(a,b,h,wrong_half,n)
    except AssertionError:rejections+=1
    else:raise AssertionError('One-bit half defect accepted')
    if kind==1:assert n==2048 and ref in [0,1,2];refs[ident]=(a,h)
    else:assert n==case_rows[normal];normal+=1
  assert not f.read(1),'Trailing archive'
 assert normal==15 and len(refs)==3 and timed==168 and rejections==36 and fp64==216
 measured=rows[2:];parent=sum(v['parent_ms'] for v in measured)/(12*48);candidate=sum(v['fused_ms'] for v in measured)/(12*48)
 timing={'pairs':rows,'parent_ms_per_call':parent,'fused_ms_per_call':candidate,'latency_delta_percent':(candidate/parent-1)*100,'improving_pairs':sum(v['fused_ms']<v['parent_ms'] for v in measured),'measured_pairs':12,'model_throughput_claim':False}
 return {'passed':True,'exact_bits':True,'full_array_pairs':120,'encoded_operand_cases':18,'half_round_checked_values':sum(case_rows)*M+3*2048*M,'negative_controls':rejections,'fp64_witnesses':fp64,'fp64_max_abs':maxerror,'timed_complete_arrays':timed,'compared_parent_bytes':compared,'guards':True,'timing':timing,'model_inference':False,'quality_assessed':False}
