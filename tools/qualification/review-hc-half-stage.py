# SPDX-License-Identifier: MIT
"""Independent full-array F16 HC review; no model or GPU execution."""
import gzip,hashlib,json,math,struct
G=16;M=320;K=10240;COUNT=2049*M+2*G;CANARY=struct.pack('<f',-83.125)

def exact(a,b,n):
 assert len(a)==len(b)==COUNT*4,'Array length'
 assert a==b,'Complete parent/candidate bits differ'
 assert a[:G*4]==CANARY*G and a[(G+n*M)*4:]==CANARY*(COUNT-G-n*M),'Guard/inactive write'
 assert all(math.isfinite(v[0]) for v in struct.iter_unpack('<f',a[G*4:(G+n*M)*4])),'Nonfinite output'

def witness(w,x,a,n):
 assert len(w)==(M*K+2*G)*2 and len(x)==(n*K+2*G)*2,'Operand span'
 maximum=0
 for t in [0,n//2,n-1]:
  xv=struct.unpack_from('<10240e',x,(G+t*K)*2)
  for row in [0,1,M//2,M-1]:
   wv=struct.unpack_from('<10240e',w,(G+row*K)*2)
   assert all(math.isfinite(i) for i in xv+wv),'Nonfinite fixture operand'
   terms=[i*j for i,j in zip(wv,xv)];reference=math.fsum(terms);absolute=math.fsum(abs(t) for t in terms)
   value=struct.unpack_from('<f',a,(G+t*M+row)*4)[0];error=abs(value-reference);maximum=max(maximum,error)
   assert math.isfinite(error) and error<=absolute*1e-5+1e-7,'FP64 witness'
 return maximum

def check(root,expected_sha):
 raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_sha
 p=json.loads(raw);assert p['schema']=='synapse-lie.hc-half-stage-component.v1'
 logs=[json.loads(v) for v in (root/'fixture.jsonl').read_text().splitlines()]
 assert logs[-1]==dict(complete=True,cases=15,records=60,graph_replays=3,refusals=17,timed_complete_arrays=84,closed=True,archive_closed=True,performance_assessed=True)
 case_rows=[96,97,127,128,1023,1024,2047,2048,2049,96,96,96,2048,2048,2048]
 assert [v['rows'] for v in logs if 'case' in v]==case_rows
 refs={};normal=0;timed=0;rejections=0;fp64=0;maxerror=0;compared=0
 def take(f,n):
  v=f.read(n);assert len(v)==n,'Short archive';return v
 with gzip.open(root/'arrays.bin.gz','rb') as f:
  assert take(f,8)==b'LIEHCS01'
  for ident in range(60):
   i,n,kind,ref,nw,nx,count,flags=struct.unpack('<8Q',take(f,64))
   assert i==ident and flags==0 and count==COUNT and kind in [0,1,2]
   if kind==2:
    assert nw==nx==0 and ref in refs and n==2048
    w=x=None
   else:
    assert nw==M*K+2*G and nx==n*K+2*G
    w=take(f,nw*2);x=take(f,nx*2)
   a=take(f,count*4);b=take(f,count*4);exact(a,b,n);compared+=len(a)
   if kind==2:
    assert a==refs[ref],'Timed output differs from encoded-operand reference';timed+=2
   else:
    maxerror=max(maxerror,witness(w,x,a,n));fp64+=12
    wrong=bytearray(b);wrong[G*4]^=1
    try:exact(a,wrong,n)
    except AssertionError:rejections+=1
    else:raise AssertionError('One-bit defect accepted')
    if kind==1:assert n==2048 and ref in [0,1,2];refs[ident]=a
    else:assert n==case_rows[normal];normal+=1
  assert not f.read(1),'Trailing archive'
 assert normal==15 and len(refs)==3 and timed==84 and rejections==18 and fp64==216
 rows=[v for v in logs if 'timing_round' in v];assert len(rows)==14
 for i,v in enumerate(rows):
  assert v['timing_round']==i and v['warmup']==(i<2) and v['first']==i%2 and v['calls']==48
  assert all(math.isfinite(v[k]) and v[k]>0 for k in ['parent_ms','half_stage_ms'])
 measured=rows[2:];parent=sum(v['parent_ms'] for v in measured)/(12*48);candidate=sum(v['half_stage_ms'] for v in measured)/(12*48)
 timing={'pairs':rows,'parent_ms_per_call':parent,'half_stage_ms_per_call':candidate,'latency_delta_percent':(candidate/parent-1)*100,'improving_pairs':sum(v['half_stage_ms']<v['parent_ms'] for v in measured),'measured_pairs':12,'model_throughput_claim':False}
 return {'passed':True,'exact_bits':True,'full_array_pairs':60,'encoded_operand_cases':18,'negative_controls':rejections,'fp64_witnesses':fp64,'fp64_max_abs':maxerror,'timed_complete_arrays':timed,'compared_parent_bytes':compared,'guards':True,'timing':timing,'model_inference':False,'quality_assessed':False}
