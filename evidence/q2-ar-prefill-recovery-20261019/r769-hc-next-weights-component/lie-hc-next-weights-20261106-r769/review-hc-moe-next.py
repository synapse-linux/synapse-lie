#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Frozen full-array review and independent FP64 HC witnesses, CPU only."""
import array,gzip,hashlib,json,math,statistics,struct
from pathlib import Path
H,D,G=2560,10240,16
ROWS=[16,17,95,96,127,128,2047,2048,2049]
def value(i,kind,seed):
 x=(i^((0x9e3779b9*(kind+1))&0xffffffff)^((seed*719)&0xffffffff))&0xffffffff
 x^=x>>16;x=(x*0x7feb352d)&0xffffffff;x^=x>>15;x=(x*0x846ca68b)&0xffffffff;x^=x>>16
 return ((x%1025)-512)/1024

def exact_pair(a,b,width,active):
 assert len(a)==len(b)==(active+32)*width and a==b,'Full array differs'
 guard=G*width
 assert a[:guard]==a[-guard:]==b'\xa5'*guard,'Guard differs'
 vals=array.array('f' if width==4 else 'H');vals.frombytes(a[guard:-guard])
 assert all(map(math.isfinite,vals)) if width==4 else all(x&0x7c00!=0x7c00 for x in vals)
 return vals

def timing(records):
 rows=[r for r in records if 'timing_round' in r]
 assert len(rows)==16
 seen=set();samples={False:[],True:[]};pairs=[]
 for i,r in enumerate(rows):
  j=i//2;v=bool((j+i%2)&1)
  assert r['timing_round']==j and r['fused']==v and r['warmup']==(j<2) and r['calls']==2
  assert math.isfinite(r['milliseconds']) and r['milliseconds']>0
  seen.add((j,v))
  if j>=2:samples[v].append(r['milliseconds']/2)
 assert len(seen)==16
 for j in range(2,8):
  p={r['fused']:r['milliseconds']/r['calls'] for r in rows if r['timing_round']==j}
  pairs.append((p[True]/p[False]-1)*100)
 means={str(k):statistics.mean(v) for k,v in samples.items()}
 return dict(samples_ms={'native':samples[False],'candidate':samples[True]},means_ms={'native':means['False'],'candidate':means['True']},
  latency_change_percent=(means['True']/means['False']-1)*100,paired_change_percent=pairs,favorable_pairs=sum(x<0 for x in pairs),discarded_samples=0)

def fp64(case,rows):
 seed=case['seed'];used=case['used'];zero=case['zero'];error={k:0. for k in ('residual','scales','half','injection')};count=0
 def check(kind,a,b,atol,rtol):
  nonlocal count
  assert math.isfinite(a) and math.isfinite(b)
  error[kind]=max(error[kind],abs(a-b));assert abs(a-b)<=atol+rtol*abs(b),(kind,a,b)
  count+=1
 for t,out in rows.items():
  current=[value(t*12+i,7,seed)*8 for i in range(12)]
  gates=[2/(1+math.exp(-sum(current[s*3:s*3+3])/4)) for s in range(4)]
  shared_gate=1/(1+math.exp(-value(t*case.get('gate_stride',257),3,seed)*16))
  wk=[value(t*used+j,1,seed)*.25 for j in range(used)]
  moe=[0. if zero else sum(wk[j]*value((t*used+j)*H+i,0,seed) for j in range(used))+
       shared_gate*value(t*H+i,2,seed)*.25 for i in range(H)]
  residual=[(0. if zero else value(t*D+s*H+i,6,seed))+gates[s]*moe[i] for s in range(4)for i in range(H)]
  scales=[1/math.sqrt(sum(x*x for x in residual[s*H:(s+1)*H])/H+1e-6)for s in range(4)]
  norm=[residual[i]*scales[i//H]*(1+value(i,4,seed)*.5)for i in range(D)]
  for a,b in zip(out[0],residual):check('residual',a,b,3e-6,3e-6)
  for a,b in zip(out[1],scales):check('scales',a,b,2e-5,2e-5)
  for bits,b in zip(out[2],norm):check('half',struct.unpack('<e',struct.pack('<H',bits))[0],b,8e-4,8e-4)
  for o in range(4):
   for part in range(3):
    b=sum(norm[s*H+i]*value(o*D+s*H+i,5,seed)*.0625 for s in range(4) for i in range(part*1024,min(H,(part+1)*1024)))
    check('injection',out[3][o*3+part],b,2e-4,2e-5)
 return {'witness_values':count,'max_absolute_error':error}

def check(root,expected):
 raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected
 records=[json.loads(x)for x in (root/'fixture.jsonl').read_text().splitlines()]
 assert records[-1]==dict(passed=True,cases=9,array_pairs=72,negative_controls=72,model_inference=False)
 cases={r['case']:r for r in records if 'case'in r};assert set(cases)==set(range(9))
 assert [cases[i]['rows']for i in range(9)]==ROWS
 assert [r['invalid_bindings_refused']for r in records if 'invalid_bindings_refused'in r]==[26]
 assert [r for r in records if 'graph_variant'in r]==[{'graph_variant':0,'kernel_nodes':2},{'graph_variant':1,'kernel_nodes':1}]
 assert [r for r in records if 'graph_replay'in r]==[{'graph_replay':i,'complete_arrays_exact':True}for i in range(3)]
 assert [r for r in records if 'timed_output_round'in r]==[{'timed_output_round':i,'complete_arrays_exact':True,'matches_saved_continuation':True}for i in range(8)]
 witnesses=[];seen=set();saved={}
 with gzip.open(root/'arrays.bin.gz','rb')as f:
  while header:=f.read(40):
   assert len(header)==40
   test,n,slot,width,count=struct.unpack('<5Q',header);assert test in cases and n==ROWS[test] and slot<8
   assert (test,slot)not in seen;seen.add((test,slot));active=n*[D,4,D,12][slot%4]
   assert width==[4,4,2,4][slot%4] and count==active+32
   a,b=bytearray(),bytearray()
   for j in range(0,count*width,16384):
    z=min(16384,count*width-j);x,y=f.read(z),f.read(z);assert len(x)==len(y)==z;a.extend(x);b.extend(y)
   vals=exact_pair(a,b,width,active)
   if slot<4:
    for t in (0,n//2,n-1):saved.setdefault((test,t),{})[slot]=list(vals[t*(active//n):(t+1)*(active//n)])
   if slot==3:
    case=cases[test];assert case['seed']==139+test*617 and case['used']==(1 if test==0 else 32 if test==1 else 10) and case['zero']==(test==2)
    witnesses.append(fp64(case,{t:saved.pop((test,t))for t in (0,n//2,n-1)}))
 assert len(seen)==72 and not saved
 with (root/'arrays.bin.gz').open('rb')as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
 return dict(scope='Complete native MoE half/deferred norm plus next injection versus fused reuse',
  exact_parent_array_pairs=72,fp64_witnesses=witnesses,graph_replays=3,timed_complete_array_checks=32,
  in_place_injection=True,arrays_sha256=digest,model_inference=False,default_promoted=False,**timing(records))
