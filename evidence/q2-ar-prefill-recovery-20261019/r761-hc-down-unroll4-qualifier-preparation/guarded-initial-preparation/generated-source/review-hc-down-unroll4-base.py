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

def log_check(logs,parent_kernels=3,*,fixed_surface=False):
 assert type(fixed_surface)is bool
 assert logs[-1]==dict(complete=True,cases=15,records=60,graph_replays=3,refusals=27 if fixed_surface else 18,timed_complete_arrays=168,closed=True,archive_closed=True,performance_assessed=True)
 patterns=[2048]*3 if fixed_surface else [96]*3
 rows=[96,97,127,128,1023,1024,2047,2048,2049]+patterns+[2048,2048,2048]
 cases=[v for v in logs if 'case' in v]
 assert len(cases)==15
 for i,v in enumerate(cases):
  expected=dict(case=i,rows=rows[i],graph=i>=12,exact_bits=True,guards=True,inputs_unchanged=True)
  if fixed_surface:expected['private_candidate']=rows[i]==2048
  assert v==expected
 assert parent_kernels in (1,3)
 assert [v for v in logs if 'dispatch_graph' in v]==[dict(dispatch_graph=True,parent_kernels=parent_kernels,candidate_kernels=1,distinct_projection_functions=2)]
 times=[v for v in logs if 'timing_round' in v];assert len(times)==14
 for i,v in enumerate(times):
  assert v['timing_round']==i and v['warmup']==(i<2) and v['first']==i%2 and v['calls']==48
  assert all(math.isfinite(v[k])and v[k]>0 for k in ('parent_ms','fused_ms'))
 assert len(logs)==31
 return rows,times

def check(root,expected_sha,*,schema='synapse-lie.hc-down-chain-component.v1',parent_kernels=3,graph_validator=None):
 raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_sha
 token_schema=schema in ('synapse-lie.hc-down-tokens-native-component.v1','synapse-lie.hc-down-tokens-matched-component.v1')
 reuse_schema=schema in ('synapse-lie.hc-down-reuse-component.v1','synapse-lie.hc-down-unroll4-component.v1')
 fixed_schema=schema=='synapse-lie.hc-down-fixed-surface-component.v1' or reuse_schema
 graph_schema=token_schema or fixed_schema
 assert (schema,parent_kernels) in [('synapse-lie.hc-down-chain-component.v1',3),('synapse-lie.hc-down-retire-component.v1',1),('synapse-lie.hc-down-tile-component.v1',1),('synapse-lie.hc-down-stage-component.v1',1)] or (graph_schema and parent_kernels==1)
 assert graph_schema==(graph_validator is not None),'Missing or unexpected graph validator'
 p=json.loads(raw);assert p['schema']==schema and p['cases']==['fixture'] and p['performance_assessed'] and p['array_encoding']=='hc-chain-typed-v1'
 assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
 logs=[json.loads(v) for v in (root/'fixture.jsonl').read_text().splitlines()]
 graph=None
 if graph_schema:
  graph=graph_validator(logs)
  logs=[v for v in logs if not any(k in v for k in ('graph_bank','graph_node','graph_edge'))]
 if reuse_schema:
  assert [v for v in logs if 'conditioning'in v]==[dict(conditioning=True,idle_ms_per_arm=500,graph_replays_per_arm=64,complete_calls_per_arm=192,excluded_from_events=True)]
  logs=[v for v in logs if 'conditioning'not in v]
 case_rows,rows=log_check(logs,parent_kernels,fixed_surface=fixed_schema)
 refs={};normal=0;timed=0;rejections=0;fp64=0;maxerror=0;compared=0
 private_records=private_witnesses=0
 graph_previous=None;timing_operand_hashes={}
 def take(f,n):
  v=f.read(n);assert len(v)==n,'Short archive';return v
 with gzip.open(root/'arrays.bin.gz','rb') as f:
  assert take(f,8)==b'LIEHCX01'
  for ident in range(60):
   i,n,kind,ref,nw,nx,count,flags=struct.unpack('<8Q',take(f,64))
   assert i==ident and flags==1 and count==COUNT and kind in [0,1,2]
   if fixed_schema:
    expected_kind=0 if ident<15 else (1 if ident<18 else 2)
    expected_ref=0 if ident<15 else (ident-15 if ident<18 else 15+(ident-18)%3)
    assert kind==expected_kind and ref==expected_ref,'Fixed-surface record order/reference'
    if n==2048:private_records+=1
   if kind==2:
    assert nw==nx==0 and ref in refs and n==2048
    w=x=None
   else:
    assert nw==M*K+2*G and nx==n*K+2*G
    w=take(f,nw*2);x=take(f,nx*2)
   a=take(f,count*4);b=take(f,count*4);h=take(f,count*2);hb=take(f,count*2);exact(a,b,n);half_exact(a,b,h,hb,n,kind!=2);compared+=len(a)+len(h)
   if parent_kernels==1 and ident==10:
    assert kind==0 and n==(2048 if fixed_schema else 96) and w==bytes(len(w)) and x==bytes(len(x)),'Wrong zero-input case'
    zero_pair(a,h,n)
   if kind==2:
    assert(a,h)==refs[ref],'Timed output differs from encoded-operand reference';timed+=4
   else:
    maxerror=max(maxerror,witness(w,x,a,n));fp64+=12
    if fixed_schema and n==2048:private_witnesses+=12
    wrong=bytearray(b);wrong[G*4]^=1
    try:exact(a,wrong,n)
    except AssertionError:rejections+=1
    else:raise AssertionError('One-bit defect accepted')
    wrong_half=bytearray(hb);wrong_half[G*2]^=1
    try:half_exact(a,b,h,wrong_half,n)
    except AssertionError:rejections+=1
    else:raise AssertionError('One-bit half defect accepted')
    if kind==1:
     assert n==2048 and ref in [0,1,2];refs[ident]=(a,h)
     timing_operand_hashes[ref]=hashlib.sha256(w+x).hexdigest()
    else:
     assert n==case_rows[normal]
     if graph_schema and normal>=12:
      if graph_previous is not None:
       oldw,oldx,olda=graph_previous
       assert w==oldw and x!=oldx and a!=olda,'Graph ignored changed encoded input'
      graph_previous=(w,x,a)
     normal+=1
  assert not f.read(1),'Trailing archive'
 assert normal==15 and len(refs)==3 and timed==168 and rejections==36 and fp64==216
 if graph_schema:assert len(set(timing_operand_hashes.values()))==3,'Repeated timing operand content'
 if fixed_schema:assert private_records==52 and private_witnesses==120,'Private candidate/fallback coverage'
 measured=rows[2:];parent=sum(v['parent_ms'] for v in measured)/(12*48);candidate=sum(v['fused_ms'] for v in measured)/(12*48)
 timing={'pairs':rows,'parent_ms_per_call':parent,'fused_ms_per_call':candidate,'latency_delta_percent':(candidate/parent-1)*100,'improving_pairs':sum(v['fused_ms']<v['parent_ms'] for v in measured),'measured_pairs':12,'model_throughput_claim':False}
 result={'passed':True,'exact_bits':True,'full_array_pairs':120,'encoded_operand_cases':18,'half_round_checked_values':sum(case_rows)*M+3*2048*M,'negative_controls':rejections,'fp64_witnesses':fp64,'fp64_max_abs':maxerror,'timed_complete_arrays':timed,'compared_parent_bytes':compared,'guards':True,'timing':timing,'model_inference':False,'quality_assessed':False}
 if graph_schema:result.update(graph=graph,changed_graph_inputs_checked=True,distinct_timing_operand_contents=3)
 if fixed_schema:result.update(private_candidate_array_pairs=2*private_records,native_fallback_array_pairs=120-2*private_records,private_candidate_FP64_witnesses=private_witnesses)
 return result

# Half-only publication is a distinct protocol: the F32 parent remains the
# independent numerical reference and the entire candidate F32 allocation must
# stay untouched. Legacy full-publication schemas/check() above remain strict.
HALF_NAMES=[
 '_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_120HcDownSiluHalfKernelILi64ELi32ELi16ELi16ELi256ELi1EEEvPKtS5_PfiiiiiP6__halff',
 '_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_124HcDownSiluHalfOnlyKernelEPKtS4_PfiiiiiP6__halff']

def half_only_arrays(a,b,h,hb,n,round_check=True):
 exact(a,a,n)
 assert len(b)==COUNT*4 and b==CANARY*COUNT,'Candidate activated-F32 write'
 half_exact(a,a,h,hb,n,round_check)


def publication_graph_check(logs,names,grids,*,candidate_four_pointer=False,parent_four_pointer=False):
 assert type(candidate_four_pointer)is bool
 assert type(parent_four_pointer)is bool and (not parent_four_pointer or candidate_four_pointer)
 assert len(names)==len(grids)==2 and names[0]!=names[1]
 all_nodes=[];all_banks=[];edges=0
 for label,size,mode in [('changed',2,None),('timing-0',3,0),('timing-1',3,1)]:
  banks=[v for v in logs if v.get('graph_bank')==label]
  nodes=[v for v in logs if v.get('graph_node')==label]
  links=[v for v in logs if v.get('graph_edge')==label]
  assert len(banks)==len(nodes)==size and len(links)==size-1,'Graph counts'
  assert sorted(v['bank'] for v in banks)==list(range(size))
  assert sorted(v['bank'] for v in nodes)==list(range(size))
  lookup={v['bank']:v for v in banks}
  for v in banks:
   assert set(v)=={'graph_bank','bank','rows','weights','input','activated','half','weight_bytes','input_bytes','activated_bytes','half_bytes'}
   assert v['rows']==2048
   assert [v[k] for k in ('weight_bytes','input_bytes','activated_bytes','half_bytes')]==[M*K*2,2048*K*2,2048*M*4,2048*M*2]
   spans=sorted([(v['weights'],v['weights']+v['weight_bytes']),(v['input'],v['input']+v['input_bytes']),(v['activated'],v['activated']+v['activated_bytes']),(v['half'],v['half']+v['half_bytes'])])
   assert all(a>0 and b>a and b<=2**64 for a,b in spans)
   assert all(spans[i][1]<=spans[i+1][0] for i in range(3)),'Aliased graph span'
   assert all(v[k]%16==0 for k in ('weights','input','activated','half')),'Graph alignment'
  for v in nodes:
   b=lookup[v['bank']];arm=v['bank'] if mode is None else mode
   expected_args=[b['weights'],b['input'],b['activated'],320,10240,2048,10240,10240,b['half'],1048576000]
   if (candidate_four_pointer and arm==1)or(parent_four_pointer and arm==0):expected_args=[b['weights'],b['input'],b['activated'],b['half']]
   assert v==dict(graph_node=label,bank=v['bank'],arm=arm,symbol=names[arm],grid=list(grids[arm]),block=[256,1,1],dynamic_lds=0,
     arguments=expected_args),'Graph explicit ABI/function'
  assert sorted((v['from'],v['to']) for v in links)==[(i,i+1) for i in range(size-1)],'Graph dependency'
  assert all(set(v)=={'graph_edge','from','to'} for v in links)
  if mode is not None:
   for k,sizekey in [('weights','weight_bytes'),('input','input_bytes'),('activated','activated_bytes'),('half','half_bytes')]:
    spans=sorted((v[k],v[k]+v[sizekey]) for v in banks)
    assert all(spans[i][1]<=spans[i+1][0] for i in range(size-1)),'Repeated timing bank'
  all_nodes+=nodes;all_banks+=banks;edges+=len(links)
 # Same immutable operands, separate destinations between the two arms.
 changed=[v for v in all_banks if v['graph_bank']=='changed']
 assert changed[0]['weights']==changed[1]['weights'] and changed[0]['input']==changed[1]['input']
 assert changed[0]['activated']!=changed[1]['activated'] and changed[0]['half']!=changed[1]['half']
 by={(v['graph_bank'],v['bank']):v for v in all_banks}
 for bank in range(3):
  a,b=by['timing-0',bank],by['timing-1',bank]
  assert a['weights']==b['weights'] and a['input']==b['input']
  assert a['activated']!=b['activated'] and a['half']!=b['half']
 # Every output bank is disjoint from every other output and every input;
 # the only repeated spans are the explicitly shared W/X of matched arms.
 spans=[]
 for v in all_banks:
  group='changed' if v['graph_bank']=='changed' else 'timing'
  for role,sizekey in [('weights','weight_bytes'),('input','input_bytes'),('activated','activated_bytes'),('half','half_bytes')]:
   key=(group,role,0 if group=='changed' else v['bank'])
   if role in ('activated','half'):key+=(v['graph_bank'],v['bank'])
   spans.append((v[role],v[role]+v[sizekey],key))
 for i,(a,b,key) in enumerate(spans):
  for c,d,other in spans[i+1:]:
   assert b<=c or d<=a or (a==c and b==d and key==other),'Cross-bank graph alias'
 assert len(all_nodes)==8 and edges==5
 assert len([v for v in logs if any(k in v for k in ('graph_bank','graph_node','graph_edge'))])==21,'Unexpected graph record'
 return dict(actual_graphs=3,kernel_nodes=8,explicit_arguments=32 if parent_four_pointer else 56 if candidate_four_pointer else 80,dependency_edges=5,distinct_timing_banks=3)


def half_graph_check(logs):
 return publication_graph_check(logs,HALF_NAMES,((5,64,1),(5,64,1)))


def check_half_only(root,expected_sha):
 raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_sha
 p=json.loads(raw);assert p['schema']=='synapse-lie.hc-down-half-only-component.v1'
 assert p['cases']==['fixture'] and p['performance_assessed'] and p['array_encoding']=='hc-half-only-typed-v1'
 assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
 logs=[json.loads(v) for v in (root/'fixture.jsonl').read_text().splitlines()]
 graph=half_graph_check(logs)
 base=[v for v in logs if not any(k in v for k in ('graph_bank','graph_node','graph_edge'))]
 case_rows,rows=log_check(base,1);assert len(logs)==52
 refs={};normal=timed=rejections=fp64=compared=0;maxerror=0
 graph_previous=None;timing_operand_hashes={}
 def take(f,n):
  v=f.read(n);assert len(v)==n,'Short half-only archive';return v
 with gzip.open(root/'arrays.bin.gz','rb') as f:
  assert take(f,8)==b'LIEHCH01'
  for ident in range(60):
   i,n,kind,ref,nw,nx,count,flags=struct.unpack('<8Q',take(f,64))
   assert i==ident and flags==2 and count==COUNT and kind in [0,1,2]
   expected_kind=0 if ident<15 else (1 if ident<18 else 2)
   expected_ref=0 if ident<15 else (ident-15 if ident<18 else 15+(ident-18)%3)
   assert kind==expected_kind and ref==expected_ref,'Half-only record order/reference'
   if kind==2:
    assert nw==nx==0 and ref in refs and n==2048
    w=x=None
   else:
    assert nw==M*K+2*G and nx==n*K+2*G
    w=take(f,nw*2);x=take(f,nx*2)
   a=take(f,count*4);b=take(f,count*4);h=take(f,count*2);hb=take(f,count*2)
   half_only_arrays(a,b,h,hb,n,kind!=2);compared+=len(a)+len(b)+len(h)+len(hb)
   if ident==10:
    assert kind==0 and n==96 and w==bytes(len(w)) and x==bytes(len(x)),'Wrong zero fixture'
    zero_pair(a,h,n)
   if kind==2:
    assert (a,h)==refs[ref],'Timed arrays differ from independent reference';timed+=4
   else:
    maxerror=max(maxerror,witness(w,x,a,n));fp64+=12
    for which in ('F32 candidate','half candidate'):
     bad=bytearray(b if which=='F32 candidate' else hb)
     bad[G*(4 if which=='F32 candidate' else 2)]^=1
     try:half_only_arrays(a,bad if which=='F32 candidate' else b,h,hb if which=='F32 candidate' else bad,n,False)
     except AssertionError:rejections+=1
     else:raise AssertionError('Accepted injected '+which+' defect')
    if kind==1:
     assert n==2048 and ref in [0,1,2]
     timing_operand_hashes[ref]=hashlib.sha256(w+x).hexdigest();refs[ident]=(a,h)
    else:
     assert n==case_rows[normal]
     if normal>=12:
      if graph_previous is not None:
       oldw,oldx,olda=graph_previous
       assert w==oldw and x!=oldx and a!=olda,'Graph ignored changed encoded input'
      graph_previous=(w,x,a)
     normal+=1
  assert not f.read(1),'Trailing half-only archive'
 assert normal==15 and len(refs)==3 and timed==168 and rejections==36 and fp64==216
 assert len(set(timing_operand_hashes.values()))==3,'Repeated timing operand content'
 measured=rows[2:];parent=sum(v['parent_ms'] for v in measured)/(12*48);candidate=sum(v['fused_ms'] for v in measured)/(12*48)
 return {'passed':True,'half_exact_bits':True,'candidate_F32_entirely_untouched':True,'complete_records':60,'encoded_operand_cases':18,
  'half_round_checked_values':sum(case_rows)*M+3*2048*M,'negative_controls':rejections,'fp64_witnesses':fp64,'fp64_max_abs':maxerror,
  'timed_complete_arrays':timed,'full_array_bytes_checked':compared,'guards':True,'graph':graph,
  'timing':{'pairs':rows,'parent_ms_per_call':parent,'candidate_ms_per_call':candidate,'latency_delta_percent':(candidate/parent-1)*100,
    'improving_pairs':sum(v['fused_ms']<v['parent_ms'] for v in measured),'measured_pairs':12,'model_throughput_claim':False},
  'model_inference':False,'quality_assessed':False}
