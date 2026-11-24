# SPDX-License-Identifier: MIT
"""Independent complete GDN arrays, scalar witnesses and negative controls."""
import gzip,hashlib,json,math,struct
G=16;KH=16;VH=48;D=128;C=10240;S=16384;MaxN=2049;State=VH*D*D;Hist=3*C
ROWS=[16,17,31,32,33,2047,2048,2049,31,31,31,2048,2048,2048]

def exact(a,b):
 assert len(a)==len(b) and a==b,'Complete exact array differs'

def guard(v,size,active):
 assert v[:G*size]==b'\xff'*(G*size) and v[(G+active)*size:]==b'\xff'*(len(v)-(G+active)*size),'Guard/inactive write'

def state_witness(conv,qn,kn,initial,final,n):
 maximum=0
 for h in [0,17,47]:
  kh=h%KH;values={r:list(struct.unpack_from('<128f',initial,(G+(h*D+r)*D)*4)) for r in [63,64]}
  for t in range(n):
   key=struct.unpack_from('<128f',conv,(G+t*C+(KH+kh)*D)*4)
   invk=struct.unpack_from('<f',qn,(G+(t*KH+kh)*3)*4)[0]
   decay,beta=struct.unpack_from('<2f',kn,(G+(t*VH+h)*2)*4)
   for r in [63,64]:
    old=[v*decay for v in values[r]];u=math.fsum(a*b for a,b in zip(old,key))
    v=struct.unpack_from('<f',conv,(G+t*C+2*KH*D+h*D+r)*4)[0]
    update=(v-u*invk)*beta*invk
    values[r]=[a+update*b for a,b in zip(old,key)]
  for r in [63,64]:
   observed=struct.unpack_from('<128f',final,(G+(h*D+r)*D)*4)
   for a,b in zip(values[r],observed):
    error=abs(a-b);maximum=max(maximum,error)
    assert math.isfinite(error) and error<=1e-5+abs(a)*1e-4,'FP64 state witness'
 return maximum

def output_witness(raw,qkv,norm,out,n):
 maximum=0
 gamma=struct.unpack_from('<128f',norm,G*4)
 for t in [0,n//2,n-1]:
  for h in [0,17,47]:
   row=t*VH+h;v=struct.unpack_from('<128f',raw,(G+row*D)*4)
   inv=1/math.sqrt(math.fsum(i*i for i in v)/D+struct.unpack('<f',struct.pack('<f',1e-6))[0])
   z=struct.unpack_from('<128f',qkv,(G+t*S+C+h*D)*4)
   for dim in [0,31,63,64,127]:
    reference=v[dim]*inv*gamma[dim]/(1+math.exp(-z[dim]))
    actual=struct.unpack_from('<e',out,(G+row*D+dim)*2)[0]
    error=abs(reference-actual);maximum=max(maximum,error)
    assert math.isfinite(error) and error<=abs(reference)*.001+6e-8,'FP64 norm/gate/half witness'
 return maximum

def check(root,expected_sha):
 raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_sha
 p=json.loads(raw);assert p['schema']=='synapse-lie.gdn-fused-half-component.v1'
 logs=[json.loads(v) for v in (root/'fixture.jsonl').read_text().splitlines()]
 assert logs[-1]==dict(complete=True,cases=14,graph_replays=3,refusals=23,timed_complete_arrays=252,closed=True,archive_closed=True,performance_assessed=True)
 case_logs=[v for v in logs if 'case' in v]
 assert len(case_logs)==11 and [v['case'] for v in case_logs]==list(range(11))
 assert [v['rows'] for v in case_logs]==ROWS[:11] and [v['graph'] for v in case_logs]==[False]*8+[True]*3
 assert all(v['exact'] and v['raw_untouched'] for v in case_logs)
 negative=0;state_max=0;out_max=0;array_pairs=0;compared=0
 def take(f,n):
  v=f.read(n);assert len(v)==n,'Short archive';return v
 with gzip.open(root/'arrays.bin.gz','rb') as f:
  assert take(f,8)==b'LIEGDNF1'
  for case,n in enumerate(ROWS):
   ident,got,kind,flags=struct.unpack('<4Q',take(f,32));assert (ident,got,kind,flags)==(case,n,int(case>=11),0)
   inputs=[]
   for count in [n*S+2*G,n*C+Hist+2*G,n*VH*2+2*G,VH+2*G,VH+2*G,D+2*G,State+2*G,Hist+2*G]:
    size,seen=struct.unpack('<2Q',take(f,16));assert size==4 and seen==count;inputs.append(take(f,size*count))
   arrays=[]
   for slot,(size,count,active) in enumerate([(4,State+2*G,State),(4,Hist+2*G,Hist),(4,n*KH*3+2*G,n*KH*3),(4,n*VH*2+2*G,n*VH*2),(2,MaxN*VH*D+2*G,n*VH*D),(4,MaxN*VH*D+2*G,n*VH*D)]):
    sz,seen=struct.unpack('<2Q',take(f,16));assert (sz,seen)==(size,count)
    a=bytearray();b=bytearray()
    for off in range(0,count,4096):
     length=min(4096,count-off)*size;aa=take(f,length);bb=take(f,length)
     if slot==5:assert bb==b'\xff'*length,'Candidate wrote global raw'
     else:exact(aa,bb)
     a.extend(aa);b.extend(bb)
    guard(a,size,active)
    code='<e' if size==2 else '<f'
    assert all(math.isfinite(v[0]) for v in struct.iter_unpack(code,a[G*size:(G+active)*size])),'Nonfinite/unwritten output'
    arrays.append(bytes(a));array_pairs+=1;compared+=len(a)
    if slot in [0,4]:
     bad=bytearray(b);bad[G*size]^=1
     try:exact(a,bad)
     except AssertionError:negative+=1
     else:raise AssertionError('Wrong state/half accepted')
   # History must contain the final three physical input rows, not an old prefix.
   for t in range(3):
    expected=inputs[0][(G+(n-3+t)*S)*4:(G+(n-3+t)*S+C)*4]
    assert arrays[1][(G+t*C)*4:(G+(t+1)*C)*4]==expected,'History frontier'
   state_max=max(state_max,state_witness(inputs[1],arrays[2],arrays[3],inputs[6],arrays[0],n))
   out_max=max(out_max,output_witness(arrays[5],inputs[0],inputs[5],arrays[4],n))
  assert not f.read(1),'Trailing archive'
 assert array_pairs==84 and negative==28
 rows=[v for v in logs if 'timing_round' in v];assert len(rows)==14
 for i,v in enumerate(rows):
  assert v['timing_round']==i and v['warmup']==(i<2) and v['first']==i%2 and v['calls']==3
  assert v['complete_reference_cases']==[11,12,13] and v['full_arrays_compared_before_reuse']
  assert all(math.isfinite(v[k]) and v[k]>0 for k in ['parent_ms','fused_ms'])
 measured=rows[2:];parent=sum(v['parent_ms'] for v in measured)/36;fused=sum(v['fused_ms'] for v in measured)/36
 return {'passed':True,'exact_bits':True,'array_pairs':array_pairs,'exact_array_pairs':70,'raw_contract_pairs':14,'negative_controls':negative,'full_input_output_records':14,'state_fp64_witness_values':14*3*2*128,'half_fp64_witness_values':14*3*3*5,'fp64_state_max_abs':state_max,'fp64_output_max_abs':out_max,'raw_candidate_untouched':True,'history_frontier_verified':True,'compared_parent_bytes':compared,'timed_complete_arrays':252,'timing_arrays_losslessly_deduplicated_to_cases':[11,12,13],'model_inference':False,'timing':{'pairs':rows,'parent_ms_per_call':parent,'fused_ms_per_call':fused,'latency_delta_percent':(fused/parent-1)*100,'improving_pairs':sum(v['fused_ms']<v['parent_ms'] for v in measured),'measured_pairs':12,'model_throughput_claim':False}}
