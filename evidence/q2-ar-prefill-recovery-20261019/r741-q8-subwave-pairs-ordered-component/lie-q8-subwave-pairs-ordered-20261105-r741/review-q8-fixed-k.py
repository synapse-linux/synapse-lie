# SPDX-License-Identifier: MIT
"""Review saved complete Q8 arrays and encoded operands without GPU access."""
import gzip,hashlib,json,math,struct
from pathlib import Path
G=16;K=2560;COUNT=16384+2*G;CANARY=struct.pack('<f',-83.125)

def exact(a,b,m):
 assert len(a)==len(b)==COUNT*4,'Array length'
 assert a==b,'Complete parent/candidate bits differ'
 assert a[:G*4]==CANARY*G and a[(G+m)*4:]==CANARY*(COUNT-G-m),'Guard/inactive write'
 assert all(math.isfinite(v[0]) for v in struct.iter_unpack('<f',a[G*4:(G+m)*4])),'Nonfinite output'

def witness(w,x,a,m):
 assert len(w)==(m*80+2*G)*34 and len(x)==(80+2*G)*36,'Encoded operand span'
 maximum=0
 for row in [0,1,m//2,m-1]:
  terms=[]
  for b in range(80):
   off=(G+row*80+b)*34;d=struct.unpack_from('<e',w,off)[0]
   dx=struct.unpack_from('<e',x,(G+b)*36)[0]
   qw=struct.unpack_from('<32b',w,off+2);qx=struct.unpack_from('<32b',x,(G+b)*36+4)
   assert math.isfinite(d) and math.isfinite(dx),'Nonfinite fixture scale'
   terms.extend(d*dx*i*j for i,j in zip(qw,qx))
  reference=math.fsum(terms);absolute=math.fsum(abs(t) for t in terms)
  value=struct.unpack_from('<f',a,(G+row)*4)[0]
  error=abs(value-reference);maximum=max(maximum,error)
  assert math.isfinite(error) and error<=absolute*1e-5+1e-9,'FP64 witness'
 return maximum

def timing_check(logs,cooperative=False):
 field='k_cooperative_ms' if cooperative else 'fixed_k_ms'
 timing={}
 for m in [16384,13312]:
  rows=[v for v in logs if 'timing_round' in v and v['m']==m];assert len(rows)==14
  for i,v in enumerate(rows):
   assert v['timing_round']==i and v['warmup']==(i<2) and v['first']==i%2 and v['calls']==96
   assert all(math.isfinite(v[k]) and v[k]>0 for k in ['parent_ms',field])
  measured=rows[2:];parent=sum(v['parent_ms'] for v in measured)/(12*96);fixed=sum(v[field] for v in measured)/(12*96)
  timing[str(m)]={'pairs':rows,'parent_ms_per_call':parent,field+'_per_call':fixed,'latency_delta_percent':(fixed/parent-1)*100,'improving_pairs':sum(v[field]<v['parent_ms'] for v in measured),'measured_pairs':12,'model_throughput_claim':False}
 return timing

def check(root,expected_sha):
 raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_sha
 p=json.loads(raw);assert p['schema'] in ('synapse-lie.q8-fixed-k-component.v1','synapse-lie.q8-k-cooperative-component.v1')
 cooperative=p['schema']=='synapse-lie.q8-k-cooperative-component.v1'
 logs=[json.loads(v) for v in (root/'fixture.jsonl').read_text().splitlines()]
 assert logs[-1]==dict(complete=True,cases=13,records=103,graph_replays=3,refusals=16,timed_complete_arrays=168,closed=True,archive_closed=True,performance_assessed=True)
 assert len([v for v in logs if 'case' in v])==13
 if cooperative:
  assert [v for v in logs if 'dispatch_graph' in v]==[dict(dispatch_graph=True,kernel_nodes=2,block32=1,block64=1,distinct_functions=2,grid_x=16384)]
 refs={};normal=0;timed=0;rejections=0;fp64=0;maxerror=0;compared=0
 def take(f,n):
  v=f.read(n);assert len(v)==n,'Short archive';return v
 with gzip.open(root/'arrays.bin.gz','rb') as f:
  assert take(f,8)==b'LIEQ8K01'
  for expected_id in range(103):
   ident,m,kind,ref,nw,nx,count,flags=struct.unpack('<8Q',take(f,64))
   assert ident==expected_id and flags==0 and count==COUNT and m in [16384,13312]
   assert kind in [0,1,2]
   if kind==2:
    assert nw==nx==0 and ref in refs and refs[ref][0]==m
    w=x=None
   else:
    assert nw==m*80+2*G and nx==80+2*G
    w=take(f,nw*34);x=take(f,nx*36)
   a=take(f,count*4);b=take(f,count*4);exact(a,b,m);compared+=len(a)
   if kind==2:
    assert a==refs[ref][1],'Timed result differs from retained reference';timed+=2
   else:
    maxerror=max(maxerror,witness(w,x,a,m));fp64+=4
    wrong=bytearray(b);wrong[G*4]^=1
    try:exact(a,wrong,m)
    except AssertionError:rejections+=1
    else:raise AssertionError('One-bit defect accepted')
    if kind==1:
     assert ref in [0,1,2];refs[ident]=(m,a)
    else:normal+=1
  assert not f.read(1),'Unexpected trailing archive'
 assert normal==13 and len(refs)==6 and timed==168 and rejections==19 and fp64==76
 timing=timing_check(logs,cooperative)
 return {'passed':True,'exact_bits':True,'full_array_pairs':103,'encoded_operand_cases':19,'negative_controls':rejections,'fp64_witnesses':fp64,'fp64_max_abs':maxerror,'timed_complete_arrays':timed,'compared_parent_bytes':compared,'guards':True,'timing':timing,'model_inference':False,'quality_assessed':False}
