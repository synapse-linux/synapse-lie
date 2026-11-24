# SPDX-License-Identifier: MIT
"""Independent saved full Q8 pack/output, FP64 and actual graph contracts; CPU only."""
import gzip,hashlib,json,math,struct
from pathlib import Path
import numpy as np
G=16;K=2560;MG=64;COUNT=16384+2*G;CANARY=struct.pack("<f",-83.125)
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

def packing(w,packed,m,k=2560,all_scales=False):
 blocks=m*(k//32);size=((blocks+7)//8)*272
 assert len(w)==(blocks+2*G)*34 and len(packed)==size+2*MG,'Packing spans'
 assert packed[:MG]==packed[-MG:]==bytes([0xa5])*MG,'Packing guard'
 source=np.frombuffer(w,dtype=np.uint8).reshape(-1,34)[G:G+blocks]
 payload=np.frombuffer(packed,dtype=np.uint8,count=size,offset=MG).reshape(-1,272)
 scales=payload[:,:16].copy().reshape(-1,2)
 codes=payload[:,16:].copy().reshape(-1,32)
 assert np.array_equal(source[:,2:],codes[:blocks]),'Packed codes differ'
 assert np.array_equal(source[:,:2],scales[:blocks]),'Packed scale bits differ'
 assert np.all(scales[blocks:]==0xa5) and np.all(codes[blocks:]==0xa5),'Partial tile poison changed'
 if all_scales:assert np.array_equal(source[:,:2].copy().reshape(-1).view('<u2'),np.arange(65536,dtype='<u2')),'Missing exhaustive scale patterns'
 return blocks

def full_rows(w,x,a,m):
 assert len(w)==(m*80+2*G)*34 and len(x)==(80+2*G)*36,'Encoded operand span'
 weights=np.frombuffer(w,dtype=np.uint8).reshape(-1,34)[G:G+m*80].reshape(m,80,34)
 activation=np.frombuffer(x,dtype=np.uint8).reshape(-1,36)[G:G+80]
 dx=activation[:,:2].copy().reshape(-1).view('<f2').astype(np.float64)
 qx=activation[:,4:].view(np.int8).astype(np.int32)
 values=np.frombuffer(a,dtype='<f4')[G:G+m].astype(np.float64)
 assert np.all(np.isfinite(dx)),'Nonfinite input scale'
 maximum=0.0
 for row in range(0,m,256):
  v=weights[row:row+256];dw=v[:,:,:2].copy().reshape(-1).view('<f2').astype(np.float64).reshape(-1,80)
  assert np.all(np.isfinite(dw)),'Nonfinite weight scale'
  products=v[:,:,2:].view(np.int8).astype(np.int32)*qx[None,:,:]
  dot=products.sum(axis=2,dtype=np.int64)
  reference=(dot*dw*dx).sum(axis=1,dtype=np.float64)
  absolute=(np.abs(products).sum(axis=2,dtype=np.int64)*np.abs(dw*dx)).sum(axis=1,dtype=np.float64)
  errors=np.abs(values[row:row+len(v)]-reference);maximum=max(maximum,float(errors.max()))
  assert np.all(np.isfinite(errors)) and np.all(errors<=absolute*1e-5+1e-9),'Full-row FP64'
 return maximum

def graph_contract(logs,symbols):
 assert set(symbols)=={'native','candidate'} and len(set(symbols.values()))==2
 assert all(type(v)is str and v.startswith('_Z') for v in symbols.values())
 expected={'changed':(2,16384,None)}|{f'timing-{m}-{a}':(3,m,a) for m in (16384,13312) for a in (0,1)}
 for field in ('graph_bank','graph_node','graph_edge'):
  assert {x[field] for x in logs if field in x}==set(expected),'Unknown/missing graph label'
 banks_by_label={};arguments=0
 for label,(count,m,arm) in expected.items():
  banks=[x for x in logs if x.get('graph_bank')==label]
  nodes=[x for x in logs if x.get('graph_node')==label]
  edges=[x for x in logs if x.get('graph_edge')==label]
  assert len(banks)==len(nodes)==count and len(edges)==count-1,'Graph inventory'
  assert {x['bank'] for x in banks}=={x['bank'] for x in nodes}==set(range(count)),'Graph bank IDs'
  by_id={x['bank']:x for x in banks};banks_by_label[label]=by_id
  for b in banks:
   assert set(b)=={'graph_bank','bank','m','k','source','mirror','input','output','source_bytes','mirror_bytes','input_bytes','output_bytes'}
   assert b['m']==m and b['k']==2560 and b['source_bytes']==b['mirror_bytes']==m*80*34 and b['input_bytes']==2880 and b['output_bytes']==m*4
   spans=[(b[f],b[f+'_bytes']) for f in ('source','mirror','input','output')]
   for i,(p,n) in enumerate(spans):
    assert type(p)is int and 0<p<2**64-n and p%([2,16,4,4][i])==0,'Graph pointer span/alignment'
    assert all(p+n<=q or q+qn<=p for q,qn in spans[:i]),'Graph aliases'
  for node in nodes:
   assert set(node)=={'graph_node','bank','arm','symbol','grid','block','dynamic_lds','arguments'}
   bank=node['bank'];b=by_id[bank];a=bank if arm is None else arm
   args=[b['mirror'],b['input'],b['output']] if a else [b['source'],b['input'],b['output']]
   assert node['arm']==a and node['symbol']==symbols['candidate' if a else 'native']
   assert node['grid']==[m,1,1] and node['block']==[64,1,1] and node['dynamic_lds']==0
   assert node['arguments']==args,'Actual graph argument differs';arguments+=len(args)
  assert all(set(e)=={'graph_edge','from','to'} for e in edges)
  assert {(e['from'],e['to']) for e in edges}=={(i,i+1) for i in range(count-1)},'Graph dependencies'
  if arm is not None:
   for field in ('source','mirror','input','output'):
    ranges=[(b[field],b[field+'_bytes']) for b in banks]
    for i,(p,n) in enumerate(ranges):assert all(p+n<=q or q+qn<=p for q,qn in ranges[:i]),'Timing banks overlap'
 for m in (16384,13312):
  for bank in range(3):
   a=banks_by_label[f'timing-{m}-0'][bank];b=banks_by_label[f'timing-{m}-1'][bank]
   assert all(a[k]==b[k] for k in ('source','mirror','input')),'Timing arms use different operands'
   assert a['output']+a['output_bytes']<=b['output'] or b['output']+b['output_bytes']<=a['output'],'Timing arms share outputs'
 return dict(graphs=5,nodes=14,edges=9,explicit_pointer_arguments=arguments,both_consumers_threads=64)

def timing_check(logs):
 result={}
 for m in (16384,13312):
  rows=[v for v in logs if 'timing_round' in v and v['m']==m];assert len(rows)==14
  for i,row in enumerate(rows):
   assert set(row)=={'timing_round','m','warmup','first','calls','native_ms','tile_ms'}
   assert row['timing_round']==i and type(row['warmup'])is bool and row['warmup']==(i<2) and row['first']==i%2 and row['calls']==96
   assert all(type(row[k])in(int,float) and math.isfinite(row[k]) and row[k]>0 for k in ('native_ms','tile_ms'))
  measured=rows[2:];native=sum(v['native_ms'] for v in measured)/(12*96);tile=sum(v['tile_ms'] for v in measured)/(12*96)
  result[str(m)]=dict(all_pairs=rows,native_ms_per_call=native,tile_ms_per_call=tile,latency_delta_percent=(tile/native-1)*100,improving_pairs=sum(v['tile_ms']<v['native_ms'] for v in measured),measured_pairs=12)
 packing_rows=[v for v in logs if 'packing_ms' in v];assert len(packing_rows)==17
 for row in packing_rows:
  assert set(row)=={'packing_ms','m','pattern','salt','mirror_bytes'} and row['m'] in (16384,13312)
  assert row['mirror_bytes']==row['m']*80*34 and math.isfinite(row['packing_ms']) and row['packing_ms']>0
 return dict(consumer=result,packing_observations=packing_rows,packing_not_in_steady_state_timer=True,model_throughput_claim=False)

def arrays(path):
 refs={};timed=normal=pack_cases=fp64=negative=compared=blocks=0;maxerror=0;graph_previous=None;graph_base=None;timing_hashes={}
 def take(f,n):
  value=f.read(n);assert len(value)==n,'Short archive';return value
 with gzip.open(path,'rb') as f:
  assert take(f,8)==b'LIEQ8T01'
  for ordinal in range(111):
   ident,m,kind,ref,nw,nx,npb,count=struct.unpack('<8Q',take(f,64));assert ident==ordinal
   assert kind in (0,1,2,3)
   if kind==3:
    assert ordinal<8 and m==[1,7,8,9,255,256,257,65536][ordinal] and ref==0 and nx==count==0
    assert nw==m+2*G and npb==((m+7)//8)*272+2*MG
   else:
    assert ordinal>=8 and m in (16384,13312) and count==COUNT
    if ordinal<21:assert kind==0 and m==([16384]*5+[13312]*5+[16384]*3)[ordinal-8] and ref==0
    elif ordinal<24:assert kind==1 and m==16384 and ref==ordinal-21
    elif ordinal<66:assert kind==2 and m==16384 and ref==21+(ordinal-24)%3
    elif ordinal<69:assert kind==1 and m==13312 and ref==ordinal-63
    else:assert kind==2 and m==13312 and ref==66+(ordinal-69)%3
    if kind==2:assert nw==nx==npb==0 and ref in refs and refs[ref][0]==m
    else:assert nw==m*80+2*G and nx==80+2*G and npb==m*80*34+2*MG
   w=take(f,nw*34);x=take(f,nx*36);pm=take(f,npb)
   if kind==3:blocks+=packing(w,pm,m,32,m==65536);pack_cases+=1;continue
   a=take(f,count*4);b=take(f,count*4);exact(a,b,m);compared+=len(a)
   if kind==2:
    assert a==refs[ref][1],'Timed result differs';timed+=2
   else:
    blocks+=packing(w,pm,m);maxerror=max(maxerror,full_rows(w,x,a,m));fp64+=m
    bad=bytearray(b);bad[(G+m//2)*4]^=1
    try:exact(a,bad,m)
    except AssertionError:negative+=1
    else:raise AssertionError('One-bit output defect accepted')
    if kind==1:
     assert ref in (0,1,2) and (m,ref) not in timing_hashes
     timing_hashes[m,ref]=hashlib.sha256(w).hexdigest();refs[ident]=(m,a)
    else:
     if normal==0:graph_base=(w,x,pm,a)
     if normal>=10:
      assert normal<13 and m==16384
      gw,gx,gp,ga=graph_base if graph_previous is None else graph_previous
      assert w==gw and pm==gp,'Changed graph modified weights/mirror'
      expected=bytearray(gx);replay=normal-10
      for i in range(80+2*G):
       struct.pack_into('<H',expected,i*36,0x3000+replay*32)
       for j in range(32):expected[i*36+4+j]=(expected[i*36+4+j]*3+replay+7)&255
      assert x==expected and a!=ga,'Graph ignored changed activation'
      graph_previous=(w,x,pm,a)
     normal+=1
  assert not f.read(1),'Unexpected trailing archive'
 assert normal==13 and len(refs)==6 and timed==168 and pack_cases==8 and fp64==286720 and negative==19
 for m in (16384,13312):assert len({timing_hashes[m,i] for i in range(3)})==3,'Repeated timing matrices'
 return dict(passed=True,full_output_pairs=103,packing_cases=8,packed_blocks_checked=blocks,encoded_operand_cases=19,full_rows_FP64_checked=fp64,fp64_max_abs=maxerror,negative_output_controls=negative,timed_complete_arrays=timed,compared_bytes_per_arm=compared,changed_graph_inputs_independently_checked=True)

def check(root,expected_sha):
 root=Path(root);raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_sha
 p=json.loads(raw);assert p['schema']=='synapse-lie.q8-weight-tile-component.v1'
 logs=[json.loads(s) for s in (root/'fixture.stdout.jsonl').read_text().splitlines()]
 assert len(logs)==104 and all(any(k in row for k in ('packing_case','packing_ms','case','graph_bank','graph_node','graph_edge','timing_round','complete')) for row in logs),'Unexpected transcript rows'
 assert logs[-1]==dict(complete=True,cases=13,records=111,graph_replays=3,packing_cases=8,refusals=8,timed_complete_arrays=168,closed=True,archive_closed=True,model_inference=False)
 cases=[x for x in logs if 'case' in x];assert len(cases)==13
 for i,row in enumerate(cases):
  assert set(row)=={'case','m','changed_graph','fp64_max_abs'} and row['case']==i and row['m']==([16384]*5+[13312]*5+[16384]*3)[i] and row['changed_graph']==(i>=10)
  assert type(row['fp64_max_abs'])in(int,float) and math.isfinite(row['fp64_max_abs']) and row['fp64_max_abs']>=0
 packs=[x for x in logs if 'packing_case' in x];assert len(packs)==8
 for i,row in enumerate(packs):assert row==dict(packing_case=i+1,blocks=[1,7,8,9,255,256,257,65536][i],scale_bits_exact=True,guards=True)
 result=arrays(root/'arrays.bin.gz');result.update(graph_contract=graph_contract(logs,p['graph_symbols']),timing=timing_check(logs),model_inference=False,quality_assessed=False)
 result['actual_loaded_codeobjects']=loaded_check(root,p)
 return result

def loaded_check(root,p):
 image=root/'loaded-images';report=json.loads((image/'loaded-codeobjects.json').read_text())
 assert report['passed']is True and type(report['memory_objects_observed'])is int and report['memory_objects_observed']>=2
 assert len(report['targets'])==2 and {x['name'] for x in report['targets']}=={'parent','candidate'}
 assert set(p['loaded_images'])=={'parent','candidate'}
 result={}
 for role in ('parent','candidate'):
  want=p['loaded_images'][role];expected=(image/('expected-'+role+'.hsaco')).read_bytes()
  storage=(image/('loaded-'+role+'-storage.hsaco')).read_bytes();entry=next(x for x in report['targets'] if x['name']==role)
  assert len(expected)==want['bytes']==entry['expected_prefix_bytes'] and hashlib.sha256(expected).hexdigest()==want['sha256']
  assert len(expected)<=len(storage)==entry['loaded_storage_bytes']<=64*1024*1024 and storage[:len(expected)]==expected
  result[role]=dict(expected_codeobject_sha256=want['sha256'],expected_codeobject_bytes=len(expected),actual_storage_sha256=hashlib.sha256(storage).hexdigest(),actual_storage_bytes=len(storage),actual_storage_suffix_bytes=len(storage)-len(expected))
 assert result['parent']['expected_codeobject_sha256']==result['candidate']['expected_codeobject_sha256'],'Both consumers and packer must use the same audited module'
 return result

if __name__=='__main__':
 import sys,traceback
 root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
 try:
  p=json.loads((root/'plan.json').read_text());assert hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()==want
  for name,digest in p['staged_sha256'].items():
   with (root/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
  assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
  out.update(check(root,want),passed=True)
 except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
 (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));raise SystemExit(0 if out['passed'] else 1)
