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

def required_store_check(data,offset,active,count):
 # Independently require every convolution value and each raw boundary/Z
 # value to be written and finite. Matching poisoned arrays are not parity.
 width=M if count==COUNTS[0]else C
 assert count in COUNTS and active%width==0
 n=active//width;start=max(0,G-offset//4);end=min(len(data)//4,G+active-offset//4)
 words=memoryview(data).cast('I')
 while start<end:
  logical=offset//4+start-G;t,col=divmod(logical,width)
  stop=min(end,start+width-col)
  required=0 if width==C or t%32<3 or t%32>=29 or t+3>=n else C
  begin=max(start,start+required-col)
  assert all(word!=0xa5a5a5a5 and word&0x7f800000!=0x7f800000
             for word in words[begin:stop]),'Required store missing/nonfinite'
  start=stop

def chunk_check(a,b,offset,active,count):
 assert len(a)==len(b)==min(16384,count*4-offset),'Short array chunk'
 assert a==b,'Full arrays differ'
 for low,high in [(0,G*4),((G+active)*4,count*4)]:
  lo=max(low,offset);hi=min(high,offset+len(a))
  if hi>lo:assert a[lo-offset:hi-offset]==b'\xa5'*(hi-lo),'Guard/inactive write'
 required_store_check(a,offset,active,count)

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

def timing_check(t):
 assert len(t)==8
 for i,x in enumerate(t):
  assert x['timing_round']==i and x['warmup']==(i<2) and x['first']==i%2 and x['calls']==3
  for field in ['native_ms','candidate_ms']:assert math.isfinite(x[field]) and x[field]>0,'Invalid time'
 native=sum(x['native_ms'] for x in t[2:])/18
 candidate=sum(x['candidate_ms'] for x in t[2:])/18
 return dict(pairs=t,native_ms_per_call=native,candidate_ms_per_call=candidate,
   latency_delta_pct=(candidate/native-1)*100,improving_pairs=sum(x['candidate_ms']<x['native_ms'] for x in t[2:]),
   model_throughput_claim=False)

def compact_bindings(record,key,field,symbols,count):
 assert set(record)=={key,'native','candidate','boundary',field,'rows'}
 assert type(record['rows'])is int and record['rows']==2048
 assert record['native']==symbols['parent']and record['candidate']==symbols['candidate']and record['boundary']==symbols['boundary']
 bindings=record[field]
 assert type(bindings)is list and len(bindings)==count and all(type(x)is list and len(x)==6 for x in bindings)
 return bindings

def compact_spans(bindings,spans):
 sizes=[M*80*34,2048*2560*2,C*4*4,C*3*4,2048*M*4,2048*C*4]
 for values in bindings:
  for slot,(pointer,size)in enumerate(zip(values,sizes)):
   assert type(pointer)is int and 0<pointer<2**64 and pointer+size<2**64
   assert pointer%(2 if slot==0 else 16)==0
   same=[s for s in spans if s[0]==pointer and s[1]==pointer+size]
   if same:
    assert slot<4 and same==[(pointer,pointer+size,slot)],'Aliased graph buffers'
    continue
   assert all(pointer>=end or start>=pointer+size for start,end,_ in spans),'Overlapping graph buffers'
   spans.append((pointer,pointer+size,slot))

def compact_nodes(records,key,bindings,symbols,timing_arm=None,layouts=None):
 assert len(records)==len(bindings)*2 and {x[key]for x in records}==set(range(len(bindings)*2))
 for node in records:
  assert set(node)=={key,'name','grid','block','dynamic_lds','argument_hex'}|({'arm'}if timing_arm is not None else set())
  identity=node[key];assert type(identity)is int
  chain,stage=divmod(identity,2);arm=chain if timing_arm is None else timing_arm
  if timing_arm is not None:assert type(node['arm'])is int and node['arm']==timing_arm
  w,x,c,h,q,v=bindings[chain]
  assert node['name']==symbols['boundary'if stage else'candidate'if arm else'parent']
  assert all(type(values)is list and len(values)==3 and all(type(x)is int for x in values)for values in [node['grid'],node['block']])
  small=layouts is not None and layouts[arm]
  assert node['grid']==([40,64,3]if stage else[32,128,1]if small else[16,64,1])and node['block']==[256,1,1]
  assert node['dynamic_lds']==0 and type(node['dynamic_lds'])is int
  if stage:expected=[struct.pack('<Q',p)for p in [q,c,h,v]]+[struct.pack('<I',p)for p in [2048,C,M]]
  else:
   expected=[struct.pack('<Q',p)for p in [w,x,q,2048,M,2560]]
   full=layouts is not None or arm==0
   expected+=[struct.pack('<Q',p)for p in ([0,0,0,c,v]if full else[c,v])]
   if full:expected.append(bytes(72))
  assert type(node['argument_hex'])is list and len(node['argument_hex'])==len(expected)
  assert all(type(a)is str and bytes.fromhex(a)==b for a,b in zip(node['argument_hex'],expected)),'Graph argument differs'

def compact_edges(records,key,nodes,timing_arm=None):
 assert len(records)==nodes-1
 assert all(set(x)=={key,'from','to'}|({'arm'}if timing_arm is not None else set())and x[key]is True and
            type(x['from'])is int and type(x['to'])is int for x in records)
 if timing_arm is not None:assert all(type(x['arm'])is int and x['arm']==timing_arm for x in records)
 assert {(x['from'],x['to'])for x in records}=={(i,i+1)for i in range(nodes-1)}

def compact_graph_check(logs,symbols,*,layouts=None):
 if layouts is not None:assert type(layouts)is tuple and len(layouts)==2 and all(type(x)is bool for x in layouts)
 assert symbols and set(symbols)=={'parent','candidate','boundary'}
 assert all(type(x)is str and x.startswith('_Z')for x in symbols.values())and len(set(symbols.values()))==3
 records=[x for x in logs if 'ssm_compact_binding'in x];assert len(records)==1 and records[0]['ssm_compact_binding']is True
 arms=compact_bindings(records[0],'ssm_compact_binding','arms',symbols,2)
 assert arms[0][:4]==arms[1][:4]
 spans=[];compact_spans(arms,spans)
 compact_nodes([x for x in logs if 'ssm_compact_node'in x],'ssm_compact_node',arms,symbols,layouts=layouts)
 compact_edges([x for x in logs if 'ssm_compact_edge'in x],'ssm_compact_edge',4)
 timed=[x for x in logs if 'ssm_compact_timing_binding'in x]
 assert len(timed)==2 and {x['ssm_compact_timing_binding']for x in timed}=={0,1}
 banks={}
 for record in timed:
  arm=record['ssm_compact_timing_binding'];assert type(arm)is int
  banks[arm]=compact_bindings(record,'ssm_compact_timing_binding','banks',symbols,3)
  assert all(b[1:4]==arms[0][1:4]for b in banks[arm])
  assert len({arms[0][0]}|{b[0]for b in banks[arm]})==4
  compact_spans(banks[arm],spans)
  compact_nodes([x for x in logs if 'ssm_compact_timing_node'in x and x['arm']==arm],
                'ssm_compact_timing_node',banks[arm],symbols,arm,layouts=layouts)
  compact_edges([x for x in logs if 'ssm_compact_timing_edge'in x and x['arm']==arm],
                'ssm_compact_timing_edge',6,arm)
 assert [b[0]for b in banks[0]]==[b[0]for b in banks[1]]
 assert len([x for x in logs if 'ssm_compact_timing_node'in x])==12
 assert len([x for x in logs if 'ssm_compact_timing_edge'in x])==10
 return dict(nodes=4,argument_values=38 if layouts is not None else 34,dependency_edges=3,exact_function_symbols=True,
             timing_nodes=12,timing_argument_values=114 if layouts is not None else 102,timing_edges=10)

def conditioning_check(logs):
 records=[x for x in logs if 'conditioning_round'in x]
 expected=[dict(conditioning_round=r,arm=(r+order)%2,graph_replays=8,calls=24,
                complete_before_event=True)for r in range(8)for order in range(2)]
 assert records==expected,'Missing or different per-arm conditioning'
 for record in records:
  assert all(type(record[k])is int for k in ('conditioning_round','arm','graph_replays','calls'))
  assert record['complete_before_event']is True
 # Each pair must precede that round's timing record, after the prior round's
 # full-output check. Reject duplicated, late or interleaved conditioning.
 for r in range(8):
  at=next(i for i,x in enumerate(logs)if x.get('timing_round')==r)
  assert logs[at-2:at]==expected[r*2:r*2+2]
  if r:assert logs[at-3].get('timing_full_arrays_verified')is True and logs[at-3]['round']==r-1
 return dict(graph_replays_per_arm=8,complete_calls_per_arm=24,rounds=8,excluded_from_events=True)

def tile128_graph_check(logs,symbols):
 # Verify actual geometry before adapting only that coordinate for the shared
 # full-ABI pointer/size/edge oracle. Retained log records are never modified.
 clone=json.loads(json.dumps(logs));count=0
 for node in clone:
  if 'ssm_compact_node'not in node and 'ssm_compact_timing_node'not in node:continue
  identity=node.get('ssm_compact_node',node.get('ssm_compact_timing_node'))
  assert type(identity)is int
  stage=identity%2;arm=node.get('arm',identity//2)
  if stage==0:
   assert type(arm)is int and arm in(0,1)
   assert node['grid']==([16,128,1]if arm else[16,64,1]),'Actual SSM tile128 grid differs'
   if arm:node['grid']=[16,64,1]
   count+=1
 assert count==8
 proof=compact_graph_check(clone,symbols,layouts=(False,False))
 return dict(proof,actual_feature_grid_verified=[64,128],retained_logs_modified=False)

def token_buffer_graph_check(logs,symbols):
 clone=json.loads(json.dumps(logs));count=0
 for node in clone:
  if 'ssm_compact_node'not in node and 'ssm_compact_timing_node'not in node:continue
  identity=node.get('ssm_compact_node',node.get('ssm_compact_timing_node'))
  assert type(identity)is int
  stage=identity%2;arm=node.get('arm',identity//2)
  if stage==0:
   assert type(arm)is int and arm in(0,1)
   assert node['grid']==([8,64,1]if arm else[16,64,1]),'Actual token-buffer grid differs'
   assert node['block']==([512,1,1]if arm else[256,1,1]),'Actual token-buffer block differs'
   if arm:node['grid']=[16,64,1];node['block']=[256,1,1]
   count+=1
 assert count==8
 proof=compact_graph_check(clone,symbols,layouts=(False,False))
 return dict(proof,actual_token_grid_verified=[16,8],actual_block_verified=[256,512],retained_logs_modified=False)

def buffer_stage_graph_check(logs,symbols):
 bindings=[x for x in logs if 'ssm_buffer_stamp_binding'in x]
 assert len(bindings)==3 and {x['ssm_buffer_stamp_binding']for x in bindings}=={-1,0,1}
 for x in bindings:
  assert set(x)=={'ssm_buffer_stamp_binding','pointer','words','marks'}
  assert type(x['ssm_buffer_stamp_binding'])is int and type(x['pointer'])is int
  assert 0<x['pointer']<2**64 and x['pointer']%8==0
  assert type(x['words'])is int and x['words']==17*64*8*4
  assert type(x['marks'])is int and x['marks']==4
 assert len({x['pointer']for x in bindings})==1
 pointer=bindings[0]['pointer'];end=pointer+17*64*8*4*8;assert end<2**64
 clone=json.loads(json.dumps([x for x in logs if 'ssm_buffer_stamp_binding'not in x]))
 spans=[]
 for row in clone:
  if 'ssm_compact_binding'in row:compact_spans(row['arms'],spans)
  if 'ssm_compact_timing_binding'in row:compact_spans(row['banks'],spans)
 assert spans and all(end<=begin or limit<=pointer for begin,limit,_ in spans),'Aliased timestamp span'
 candidates=0
 for node in clone:
  if 'ssm_compact_node'not in node and 'ssm_compact_timing_node'not in node:continue
  identity=node.get('ssm_compact_node',node.get('ssm_compact_timing_node'))
  assert type(identity)is int
  stage=identity%2;arm=node.get('arm',identity//2)
  if stage==0 and arm==1:
   assert len(node['argument_hex'])==13
   assert bytes.fromhex(node['argument_hex'][12])==struct.pack('<Q',pointer)
   node['argument_hex']=node['argument_hex'][:12];candidates+=1
 assert candidates==4
 proof=compact_graph_check(clone,symbols,layouts=(False,False))
 return dict(proof,argument_values=39,timing_argument_values=117,
   timestamp_pointer_verified=True,timestamp_capacity_words=17*64*8*4,
   actual_projection_ABI_bytes=[160,168],retained_logs_modified=False)

def current_stage_graph_check(logs,symbols):
 marks=8
 bindings=[x for x in logs if 'ssm_buffer_stamp_binding'in x]
 assert len(bindings)==3 and {x['ssm_buffer_stamp_binding']for x in bindings}=={-1,0,1}
 for x in bindings:
  assert set(x)=={'ssm_buffer_stamp_binding','pointer','words','marks'}
  assert type(x['ssm_buffer_stamp_binding'])is int and type(x['pointer'])is int
  assert 0<x['pointer']<2**64 and x['pointer']%8==0
  assert type(x['words'])is int and x['words']==17*64*8*marks
  assert type(x['marks'])is int and x['marks']==marks
 assert len({x['pointer']for x in bindings})==1
 pointer=bindings[0]['pointer'];end=pointer+17*64*8*marks*8;assert end<2**64
 clone=json.loads(json.dumps([x for x in logs if 'ssm_buffer_stamp_binding'not in x]))
 spans=[]
 for row in clone:
  if 'ssm_compact_binding'in row:compact_spans(row['arms'],spans)
  if 'ssm_compact_timing_binding'in row:compact_spans(row['banks'],spans)
 assert spans and all(end<=begin or limit<=pointer for begin,limit,_ in spans),'Aliased timestamp span'
 candidates=0
 for node in clone:
  if 'ssm_compact_node'not in node and 'ssm_compact_timing_node'not in node:continue
  identity=node.get('ssm_compact_node',node.get('ssm_compact_timing_node'))
  assert type(identity)is int
  stage=identity%2;arm=node.get('arm',identity//2)
  if stage==0 and arm==1:
   assert len(node['argument_hex'])==13
   assert bytes.fromhex(node['argument_hex'][12])==struct.pack('<Q',pointer)
   node['argument_hex']=node['argument_hex'][:12];candidates+=1
 assert candidates==4
 proof=compact_graph_check(clone,symbols,layouts=(False,False))
 return dict(proof,argument_values=39,timing_argument_values=117,
   timestamp_pointer_verified=True,timestamp_capacity_words=17*64*8*marks,
   actual_projection_ABI_bytes=[160,168],retained_logs_modified=False)

def log_check(logs,group4,input_late=False,feature_reuse=False,stage=False,row_serial=False,token_reuse=False,register_a=False,wave_partition=False,expected_symbols=None,compact_q8=False,register_b=False,b_striped=False,small_tile=0,scale_register=0,full_tokens=False,b_pingpong=False,q8_address=0,tile128=False,tap_cache=False,input_buffer=False,token_buffer=False,buffer_stages=False,lds_colour=False,fixed_rows_variant="full_tokens",buffer_stage_marks=4):
 assert type(buffer_stage_marks)is int and buffer_stage_marks in (4,8) and (buffer_stages or buffer_stage_marks==4)
 assert fixed_rows_variant in ("full_tokens","grid4_fixed","k32_loop","b_lookahead") and (full_tokens or fixed_rows_variant=="full_tokens")
 assert type(full_tokens)is bool and type(b_pingpong)is bool and type(tile128)is bool and type(tap_cache)is bool and type(input_buffer)is bool and type(token_buffer)is bool and type(buffer_stages)is bool and type(lds_colour)is bool
 assert type(q8_address)is int and q8_address in (0,1,2)
 assert type(small_tile)is int and small_tile in (0,1,2,3)
 assert type(scale_register)is int and scale_register in (0,1,2,3,4)
 assert sum(bool(x) for x in (group4,input_late,feature_reuse,stage,row_serial,token_reuse,register_a,wave_partition,compact_q8,register_b,b_striped,small_tile,scale_register,full_tokens,b_pingpong,q8_address,tile128,tap_cache,input_buffer,token_buffer,buffer_stages,lds_colour))<=1,'Ambiguous SSM variant'
 assert logs[-1]==dict(complete=True,cases=11,graph_replays=3,refusals=25 if full_tokens else 22 if stage or buffer_stages else 19,closed=True,archive_closed=True,performance_assessed=not(stage or buffer_stages))
 cases=[x for x in logs if 'case' in x]
 assert len(cases)==11
 if full_tokens:
  assert all(type(row['candidate_selected'])is bool and type(row[fixed_rows_variant])is int for row in cases)
 for i,row in enumerate(cases):
  assert row==dict(case=i,rows=ROWS[i],graph=7<=i<10,mismatched_values=0,guards=True,required_stores=True,arrays=2,**({'lds_colour':1} if lds_colour else {'buffer_stages':buffer_stage_marks} if buffer_stages else {'token_buffer':1} if token_buffer else {'input_buffer':1} if input_buffer else {'tap_cache':1} if tap_cache else {'tile128':1} if tile128 else {'q8_address':q8_address} if q8_address else {fixed_rows_variant:1,'candidate_selected':ROWS[i]==2048} if full_tokens else {'scale_register':scale_register} if scale_register else {'small_tile':small_tile} if small_tile else {'b_pingpong':1} if b_pingpong else {'b_striped':1} if b_striped else {'register_b':1} if register_b else {'compact_q8':1} if compact_q8 else {'wave_partition':42} if wave_partition else {'register_a':1} if register_a else {'token_tile':256} if token_reuse else {'a_row_serial':1} if row_serial else {'stage_marks':3} if stage else {'feature_tile':512} if feature_reuse else {'input_late':1} if input_late else {'row_group':4} if group4 else {'wave_variant':1}))
 timing=timing_check([x for x in logs if 'timing_round' in x])
 if b_pingpong or b_striped or small_tile or scale_register or full_tokens or q8_address or tile128 or tap_cache or input_buffer or token_buffer or buffer_stages or lds_colour:timing['conditioning']=conditioning_check(logs)
 else:assert not any('conditioning_round'in x for x in logs)
 timed=[x for x in logs if 'timing_full_arrays_verified' in x]
 assert len(timed)==8
 for i,x in enumerate(timed):assert x==dict(timing_full_arrays_verified=True,round=i,banks=3,arms=2,reference_case=10,deduplicated_to_retained_full_arrays=True)
 assert [x for x in logs if 'dispatch_graph' in x]==[
   dict(dispatch_graph=True,kernel_nodes=4,block256=3,block512=1,distinct_projection_functions=2,candidate_grid_x=8,candidate_grid_y=64) if token_reuse or token_buffer else dict(dispatch_graph=True,kernel_nodes=4,block256=3,block512=1,distinct_projection_functions=2,candidate_grid_y=32) if feature_reuse else dict(dispatch_graph=True,kernel_nodes=4,block256=4,block512=0,distinct_projection_functions=2) if group4 or input_late or stage or row_serial or register_a or wave_partition or compact_q8 or register_b or b_pingpong or b_striped or small_tile or scale_register or full_tokens or q8_address or tile128 or tap_cache or input_buffer or buffer_stages or lds_colour else dict(dispatch_graph=True,kernel_nodes=4,block256=3,block512=1)]
 if wave_partition:
  assert expected_symbols and set(expected_symbols)=={'parent','candidate'}
  assert [x for x in logs if 'ssm_wave_partition_binding'in x]==[dict(ssm_wave_partition_binding=True,native=expected_symbols['parent'],candidate=expected_symbols['candidate'],grid=[16,64,1],threads=256,native_partition=[8,1],candidate_partition=[4,2])]
 else:assert not any('ssm_wave_partition_binding'in x for x in logs)
 if buffer_stages:timing['captured_graph']=current_stage_graph_check(logs,expected_symbols)if buffer_stage_marks==8 else buffer_stage_graph_check(logs,expected_symbols)
 elif token_buffer:timing['captured_graph']=token_buffer_graph_check(logs,expected_symbols)
 elif tile128:timing['captured_graph']=tile128_graph_check(logs,expected_symbols)
 elif scale_register or full_tokens or q8_address or tap_cache or input_buffer or token_buffer or buffer_stages or lds_colour:timing['captured_graph']=compact_graph_check(logs,expected_symbols,layouts=(False,False))
 elif small_tile:timing['captured_graph']=compact_graph_check(logs,expected_symbols,layouts=(small_tile==3,True))
 elif compact_q8 or register_b or b_striped or b_pingpong:timing['captured_graph']=compact_graph_check(logs,expected_symbols)
 else:assert not any(any(k.startswith('ssm_compact_')for k in x)for x in logs)
 assert len(logs)==(80 if buffer_stages else 77 if b_pingpong or b_striped or small_tile or scale_register or full_tokens or q8_address or tile128 or tap_cache or input_buffer or token_buffer or lds_colour else 61 if compact_q8 or register_b else 30 if wave_partition else 29)
 return timing

def check(root,expected_sha):
 raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_sha
 p=json.loads(raw);assert p['schema'] in ('synapse-lie.ssm-wave16-component.v1','synapse-lie.ssm-group4-component.v1','synapse-lie.ssm-input-late-component.v1','synapse-lie.ssm-feature-reuse-component.v1','synapse-lie.ssm-stages-component.v1','synapse-lie.ssm-stages-component.v2','synapse-lie.ssm-row-serial-component.v1','synapse-lie.ssm-token-reuse-component.v1','synapse-lie.ssm-register-a-component.v1','synapse-lie.ssm-wave-partition-component.v1','synapse-lie.ssm-compact-q8-component.v1','synapse-lie.ssm-register-b-component.v1','synapse-lie.ssm-b-striped-component.v1','synapse-lie.ssm-small-tile-component.v1','synapse-lie.ssm-scale-register-component.v1','synapse-lie.ssm-full-tokens-component.v1','synapse-lie.ssm-grid4-fixed-component.v1','synapse-lie.ssm-k32-loop-component.v1','synapse-lie.ssm-b-lookahead-component.v1','synapse-lie.ssm-b-pingpong-component.v1','synapse-lie.ssm-q8-native-address-component.v1','synapse-lie.ssm-q8-tile128-component.v1','synapse-lie.ssm-q8-tap-cache-component.v1','synapse-lie.ssm-input-buffer-component.v1','synapse-lie.ssm-q8-token-buffer-component.v1','synapse-lie.ssm-buffer-stages-component.v1','synapse-lie.ssm-current-stages-component.v1','synapse-lie.ssm-lds-colour-component.v1') and p['cases']==['fixture']
 stage=p['schema'] in ('synapse-lie.ssm-stages-component.v1','synapse-lie.ssm-stages-component.v2')
 if p['schema']in ('synapse-lie.ssm-buffer-stages-component.v1','synapse-lie.ssm-current-stages-component.v1'):
  assert p['performance_assessed']is False and p['observation_perturbation_planned']is True
 elif p['schema']in ('synapse-lie.ssm-full-tokens-component.v1','synapse-lie.ssm-grid4-fixed-component.v1','synapse-lie.ssm-k32-loop-component.v1','synapse-lie.ssm-b-lookahead-component.v1','synapse-lie.ssm-b-pingpong-component.v1','synapse-lie.ssm-q8-native-address-component.v1','synapse-lie.ssm-q8-tile128-component.v1','synapse-lie.ssm-q8-tap-cache-component.v1','synapse-lie.ssm-input-buffer-component.v1','synapse-lie.ssm-q8-token-buffer-component.v1','synapse-lie.ssm-buffer-stages-component.v1','synapse-lie.ssm-current-stages-component.v1','synapse-lie.ssm-lds-colour-component.v1'):
  # This schema separates the planned operator measurement from the outcome.
  # The outcome remains false in the frozen pre-run manifest. Actual arrays,
  # complete graph bindings and all timing records are still checked below.
  assert p['performance_assessed'] is False and p['operator_performance_planned'] is True
 else:
  assert p['performance_assessed'] is (not stage)
 group4=p['schema']=='synapse-lie.ssm-group4-component.v1'
 assert p['array_encoding']=='interleaved-16k-v1'
 logs=[json.loads(s)for s in(root/'fixture.jsonl').read_text().splitlines()]
 timing=log_check(logs,False,buffer_stages=True,buffer_stage_marks=8,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-current-stages-component.v1'else log_check(logs,False,full_tokens=True,fixed_rows_variant='b_lookahead',expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-b-lookahead-component.v1'else log_check(logs,False,full_tokens=True,fixed_rows_variant='k32_loop',expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-k32-loop-component.v1'else log_check(logs,False,full_tokens=True,fixed_rows_variant='grid4_fixed',expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-grid4-fixed-component.v1'else log_check(logs,False,lds_colour=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-lds-colour-component.v1'else log_check(logs,False,buffer_stages=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-buffer-stages-component.v1'else log_check(logs,False,token_buffer=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-q8-token-buffer-component.v1'else log_check(logs,False,input_buffer=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-input-buffer-component.v1'else log_check(logs,False,tap_cache=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-q8-tap-cache-component.v1'else log_check(logs,False,tile128=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-q8-tile128-component.v1'else log_check(logs,False,q8_address=p['comparison_id'],expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-q8-native-address-component.v1'else log_check(logs,False,b_pingpong=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-b-pingpong-component.v1'else log_check(logs,False,full_tokens=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-full-tokens-component.v1'else log_check(logs,False,scale_register=p['comparison_id'],expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-scale-register-component.v1'else log_check(logs,False,small_tile=p['comparison_id'],expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-small-tile-component.v1'else log_check(logs,False,b_striped=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-b-striped-component.v1'else log_check(logs,False,register_b=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-register-b-component.v1'else log_check(logs,False,compact_q8=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-compact-q8-component.v1'else log_check(logs,False,wave_partition=True,expected_symbols=p['function_symbols']) if p['schema']=='synapse-lie.ssm-wave-partition-component.v1'else log_check(logs,group4,
   p['schema']=='synapse-lie.ssm-input-late-component.v1',
   p['schema']=='synapse-lie.ssm-feature-reuse-component.v1',stage,
   p['schema']=='synapse-lie.ssm-row-serial-component.v1',
   p['schema']=='synapse-lie.ssm-token-reuse-component.v1',
   p['schema']=='synapse-lie.ssm-register-a-component.v1')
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
 return dict(timing=timing,negative_controls=negative_controls,timed_complete_array_comparisons=48,timing_reference_case=10,fp64_witness_pairs=44,cases=11,graph_replays=3,full_array_pairs=22,compared_bytes=compared,exact_bits=True,guards=True,arrays=hashes,model_inference=False)

if __name__=='__main__':
 root=Path(sys.argv[1]);sha=sys.argv[2];v=dict(passed=False,plan_sha256=sha,model_inference=False,quality_assessed=False,performance_assessed=True)
 try:v.update(check(root,sha),passed=True)
 except Exception as e:v['error']=repr(e)
 (root/'independent-review.json').write_text(json.dumps(v,indent=2)+'\n');print(json.dumps(v));raise SystemExit(0 if v['passed']else 1)
