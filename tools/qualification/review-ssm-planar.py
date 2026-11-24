# SPDX-License-Identifier: MIT
"""Independent full-array and tail verification, using retained gzip output."""
import gzip,hashlib,json,struct,sys,math
from pathlib import Path
G=16;N=2049;M=16384;C=10240
COUNTS=[N*M+2*G,N*C+2*G]
ROWS=[1024,1025,1055,1056,2047,2048,2049,2048,2048,2048,2048]
CANARY=b'\xa5'*4

def header_check(header,trial,slot):
 assert len(header)==32,'Short header'
 t,n,s,count=struct.unpack('<4Q',header)
 assert (t,n,s,count)==(trial,ROWS[trial],slot,COUNTS[slot]),'Array header/shape/order'
 return count

def chunk_check(a,b,offset,active,count):
 assert len(a)==len(b)==min(16384,count*4-offset),'Short array chunk'
 assert a==b,'Full arrays differ'
 for low,high in [(0,G*4),((G+active)*4,count*4)]:
  lo=max(low,offset);hi=min(high,offset+len(a))
  if hi>lo:assert a[lo-offset:hi-offset]==b'\xa5'*(hi-lo),'Guard/inactive write'

def pair_check(a,b,active,count):
 chunk_check(a,b,0,active,count)

def witness_check(w):
 weights=bytes.fromhex(w['q8_hex']);inputs=bytes.fromhex(w['input_hex'])
 assert len(weights)==80*34 and len(inputs)==2560*2
 x=struct.unpack('<2560e',inputs);products=[]
 for b in range(80):
  d=struct.unpack_from('<e',weights,b*34)[0]
  assert math.isfinite(d)
  codes=struct.unpack_from('<32b',weights,b*34+2)
  for j,q in enumerate(codes):
   half=struct.unpack('<e',struct.pack('<e',float(q)*d))[0]
   products.append(half*x[b*32+j])
 reference=math.fsum(products);absolute=math.fsum(abs(x) for x in products)
 for field in ['parent_bits','candidate_bits']:
  value=struct.unpack('<f',struct.pack('<I',w[field]))[0]
  assert math.isfinite(value) and abs(value-reference)<=1e-5*absolute+1e-7,'FP64 witness error'
 assert w['parent_bits']==w['candidate_bits'],'Witness mismatch'

def timing_check(t,key="planar_ms"):
 assert len(t)==8
 for i,x in enumerate(t):
  assert x['timing_round']==i and x['warmup']==(i<2) and x['first']==i%2 and x['calls']==3
  for field in ['native_ms',key]:assert math.isfinite(x[field]) and x[field]>0,'Invalid time'
 native=sum(x['native_ms'] for x in t[2:])/18
 candidate=sum(x[key] for x in t[2:])/18
 return dict(pairs=t,native_ms_per_call=native,**{("panel_ms_per_call" if key=="panel_ms" else "planar_ms_per_call"):candidate},
   latency_delta_pct=(candidate/native-1)*100,improving_pairs=sum(x[key]<x['native_ms'] for x in t[2:]),
   model_throughput_claim=False)

def log_check(logs,panel):
 assert logs[-1]==dict(complete=True,cases=11,graph_replays=3,refusals=16,closed=True,archive_closed=True,performance_assessed=True)
 cases=[x for x in logs if 'case' in x]
 assert len(cases)==11
 for i,row in enumerate(cases):
  assert row==dict(case=i,rows=ROWS[i],operand_variant=2 if panel else 1,graph=7<=i<10,mismatched_values=0,guards=True,required_stores=True,arrays=2)
 assert [x for x in logs if 'packing' in x]==[dict(packing=True,scale_bit_patterns=65536,codes_per_scale=256,mirror_bytes=44564480,guards=True)]
 pack=[x for x in logs if 'packing_case' in x];assert len(pack)==2
 for i,x in enumerate(pack):assert x['packing_case']==i and x['bytes']==44564480 and math.isfinite(x['pack_ms']) and x['pack_ms']>0
 timing=timing_check([x for x in logs if 'timing_round' in x],'panel_ms' if panel else 'planar_ms')
 timed=[x for x in logs if 'timing_full_arrays_verified' in x]
 assert len(timed)==8
 for i,x in enumerate(timed):assert x==dict(timing_full_arrays_verified=True,round=i,banks=3,arms=2,reference_case=10,deduplicated_to_retained_full_arrays=True)
 assert len(logs)==(32 if panel else 31)
 if panel:assert [x for x in logs if 'panel_dispatch_graph' in x]==[dict(panel_dispatch_graph=True,kernel_nodes=4,block256=4,distinct_projection_functions=2)]
 return timing,pack

def check(root,expected_sha):
 raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_sha
 p=json.loads(raw);assert p['schema'] in ('synapse-lie.ssm-planar-component.v1','synapse-lie.ssm-panel8-component.v1') and p['cases']==['fixture'] and p['performance_assessed']
 panel=p['schema']=='synapse-lie.ssm-panel8-component.v1'
 assert p['array_encoding']=='interleaved-16k-v1'
 logs=[json.loads(s)for s in(root/'fixture.jsonl').read_text().splitlines()]
 timing,pack=log_check(logs,panel)
 witness=[json.loads(x)for x in(root/'arrays.bin.gz.witness.jsonl').read_text().splitlines()]
 assert len(witness)==44
 for i,w in enumerate(witness):
  assert w['case']==i//4 and w['sample']==i%4
  assert w['token']==(ROWS[i//4]-1 if i%2 else 0)
  assert w['col']==(i%4*17 if i%4<2 else C+(i%4-2)*(M-C-1))
  witness_check(w)
 assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
 hashes=[];compared=0;negative_controls=0
 with gzip.open(root/'arrays.bin.gz','rb')as stream:
  for i,n in enumerate(ROWS):
   for slot in range(2):
    count=header_check(stream.read(32),i,slot)
    ha=hashlib.sha256();hb=hashlib.sha256()
    for offset in range(0,count*4,16384):
     length=min(16384,count*4-offset);a=stream.read(length);b=stream.read(length)
     chunk_check(a,b,offset,n*(M if slot==0 else C),count)
     if offset==0:
      corrupt=bytearray(b);corrupt[G*4]^=1
      try:chunk_check(a,bytes(corrupt),offset,n*(M if slot==0 else C),count)
      except AssertionError:negative_controls+=1
      else:raise AssertionError('One-bit corrupted complete-array checker accepted')
     if slot==0:
      for w in witness[i*4:i*4+4]:
       at=(G+w['token']*M+w['col'])*4-offset
       if 0<=at<len(a):
        assert struct.unpack_from('<I',a,at)[0]==w['parent_bits']
        assert struct.unpack_from('<I',b,at)[0]==w['candidate_bits']
     ha.update(a);hb.update(b)
    hashes.append(dict(case=i,slot=slot,parent_sha256=ha.hexdigest(),candidate_sha256=hb.hexdigest()))
    compared+=count*4
  assert stream.read(1)==b'','Trailing retained bytes'
 return dict(timing=timing,packing=pack,negative_controls=negative_controls,timed_complete_array_comparisons=48,timing_reference_case=10,packing_scale_bits=65536,fp64_witness_pairs=44,cases=11,graph_replays=3,full_array_pairs=22,compared_bytes=compared,exact_bits=True,guards=True,arrays=hashes,model_inference=False)

if __name__=='__main__':
 root=Path(sys.argv[1]);sha=sys.argv[2];v=dict(passed=False,plan_sha256=sha,model_inference=False,quality_assessed=False,performance_assessed=True)
 try:v.update(check(root,sha),passed=True)
 except Exception as e:v['error']=repr(e)
 (root/'independent-review.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v));raise SystemExit(0 if v['passed']else 1)
