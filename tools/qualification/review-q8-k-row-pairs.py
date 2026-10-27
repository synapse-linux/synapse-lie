# SPDX-License-Identifier: MIT
"""Independent complete arrays, encoded FP64, graph/argument and timing gate."""
import gzip,hashlib,importlib.util,json,math,struct
from pathlib import Path
spec=importlib.util.spec_from_file_location('q8_original_oracle',Path(__file__).with_name('review-q8-fixed-k.py'))
oracle=importlib.util.module_from_spec(spec);spec.loader.exec_module(oracle)
exact,witness=oracle.exact,oracle.witness
G,COUNT=oracle.G,oracle.COUNT

def arrays(path):
 refs={};normal=timed=fp64=negative=0;maximum=0;previous=base=None;bank_hashes={}
 def take(f,n):
  value=f.read(n);assert len(value)==n,'Short numerical archive';return value
 with gzip.open(path,'rb')as f:
  assert take(f,8)==b'LIEQ8R01'
  for ordinal in range(103):
   ident,m,kind,ref,nw,nx,count,flags=struct.unpack('<8Q',take(f,64))
   assert ident==ordinal and m in(16384,13312)and count==COUNT and flags==0
   if ordinal<13:assert kind==0 and m==([16384]*5+[13312]*5+[16384]*3)[ordinal]and ref==0
   elif ordinal<16:assert kind==1 and m==16384 and ref==ordinal-13
   elif ordinal<58:assert kind==2 and m==16384 and ref==13+(ordinal-16)%3
   elif ordinal<61:assert kind==1 and m==13312 and ref==ordinal-58
   else:assert kind==2 and m==13312 and ref==58+(ordinal-61)%3
   if kind==2:assert nw==nx==0 and ref in refs and refs[ref][0]==m
   else:assert nw==m*80+2*G and nx==80+2*G
   w=take(f,nw*34);x=take(f,nx*36);a=take(f,count*4);b=take(f,count*4);exact(a,b,m)
   if kind==2:assert a==refs[ref][1],'Timed output differs from reference';timed+=2
   else:
    maximum=max(maximum,witness(w,x,a,m));fp64+=4
    bad=bytearray(b);bad[(G+m//2)*4]^=1
    try:exact(a,bad,m)
    except AssertionError:negative+=1
    else:raise AssertionError('Output-bit defect accepted')
    if kind==1:
     assert(m,ref)not in bank_hashes
     bank_hashes[m,ref]=hashlib.sha256(w).hexdigest();refs[ident]=(m,a)
    else:
     if normal==0:base=w,x,a
     if normal>=10:
      gw,gx,ga=base if previous is None else previous
      assert w==gw,'Graph changed immutable weights'
      expected=bytearray(gx);replay=normal-10
      for i in range(80+2*G):
       struct.pack_into('<H',expected,i*36,0x3000+replay*32)
       for j in range(32):expected[i*36+4+j]=(expected[i*36+4+j]*3+replay+7)&255
      assert x==expected and a!=ga,'Graph ignored changed activation'
      previous=w,x,a
     normal+=1
  assert not f.read(1),'Trailing numerical archive data'
 assert normal==13 and len(refs)==6 and fp64==76 and timed==168 and negative==19
 for m in(16384,13312):assert len({bank_hashes[m,i]for i in range(3)})==3,'Repeated timing weight bank'
 return dict(full_output_pairs=103,encoded_operand_cases=19,fp64_witnesses=76,fp64_max_abs=maximum,
  negative_output_controls=19,timed_complete_arrays=168,changed_graph_inputs_independently_checked=True)

def graph_contract(logs,symbols,candidate_threads=64,candidate_rows=2):
 assert type(candidate_threads)is int and candidate_threads in(64,128)
 assert type(candidate_rows)is int and candidate_rows in(1,2)
 assert set(symbols)=={'native','candidate'}and len(set(symbols.values()))==2
 expected={'changed':(2,16384,None)}|{f'timing-{m}-{a}':(3,m,a)for m in(16384,13312)for a in(0,1)}
 for field in('graph_bank','graph_node','graph_edge'):assert{x[field]for x in logs if field in x}==set(expected)
 all_banks={}
 for label,(count,m,arm)in expected.items():
  banks=[x for x in logs if x.get('graph_bank')==label];nodes=[x for x in logs if x.get('graph_node')==label];edges=[x for x in logs if x.get('graph_edge')==label]
  assert len(banks)==len(nodes)==count and len(edges)==count-1
  assert{x['bank']for x in banks}=={x['bank']for x in nodes}==set(range(count))
  by_id={x['bank']:x for x in banks};all_banks[label]=by_id
  for b in banks:
   assert set(b)=={'graph_bank','bank','m','k','weights','input','output','weight_bytes','input_bytes','output_bytes'}
   assert b['m']==m and b['k']==2560 and b['weight_bytes']==m*80*34 and b['input_bytes']==2880 and b['output_bytes']==m*4
   spans=[(b[k],b[n])for k,n in [('weights','weight_bytes'),('input','input_bytes'),('output','output_bytes')]]
   for i,(p,n)in enumerate(spans):
    assert type(p)is int and 0<p<2**64-n and p%(2 if i==0 else 4)==0
    assert all(p+n<=q or q+qn<=p for q,qn in spans[:i]),'Graph aliases'
  for node in nodes:
   assert set(node)=={'graph_node','bank','arm','symbol','grid','block','dynamic_lds','arguments'}
   b=by_id[node['bank']];a=node['bank']if arm is None else arm
   assert node['arm']==a and node['symbol']==symbols['candidate'if a else'native']
   assert node['grid']==[m//candidate_rows if a else m,1,1]and node['block']==[candidate_threads if a else 64,1,1]and node['dynamic_lds']==0
   assert node['arguments']==[b['weights'],b['input'],b['output']]
  assert all(set(e)=={'graph_edge','from','to'}for e in edges)
  assert{(e['from'],e['to'])for e in edges}=={(i,i+1)for i in range(count-1)}
  if arm is not None:
   for k,n in [('weights','weight_bytes'),('input','input_bytes'),('output','output_bytes')]:
    spans=[(b[k],b[n])for b in banks]
    for i,(p,sz)in enumerate(spans):assert all(p+sz<=q or q+qn<=p for q,qn in spans[:i]),'Timing banks overlap'
 for m in(16384,13312):
  for i in range(3):
   a=all_banks[f'timing-{m}-0'][i];b=all_banks[f'timing-{m}-1'][i]
   assert a['weights']==b['weights']and a['input']==b['input']
   assert a['output']+a['output_bytes']<=b['output']or b['output']+b['output_bytes']<=a['output']
 a,b=all_banks['changed'].values();assert a['weights']==b['weights']and a['input']==b['input']and a['output']!=b['output']
 result=dict(graphs=5,nodes=14,edges=9,explicit_pointer_arguments=42,native_rows_per_CTA=1,candidate_rows_per_CTA=candidate_rows)
 result.update(dict(threads=64)if candidate_threads==64 else dict(native_threads=64,candidate_threads=128))
 return result

def timing(logs,conditioned=False):
 result={}
 for m in(16384,13312):
  rows=[x for x in logs if 'timing_round'in x and x['m']==m];assert len(rows)==14
  for i,row in enumerate(rows):
   fields={'timing_round','m','warmup','first','calls','native_ms','candidate_ms'if conditioned else'paired_ms'}
   if conditioned:fields.add('conditioning_replays')
   assert set(row)==fields
   if conditioned:assert type(row['conditioning_replays'])is int and row['conditioning_replays']==8
   assert row['timing_round']==i and row['warmup']==(i<2)and row['first']==i%2 and row['calls']==96
   assert all(type(row[k])in(int,float)and math.isfinite(row[k])and row[k]>0 for k in('native_ms','candidate_ms'if conditioned else'paired_ms'))
  if conditioned:
   # Normalize only the private timing-field spelling after strict raw-field
   # validation. Original/unconditioned saved protocols remain unchanged.
   rows=[dict((k if k!='candidate_ms'else'paired_ms',v)for k,v in row.items())for row in rows]
  measured=rows[2:];native=sum(x['native_ms']for x in measured)/(12*96);paired=sum(x['paired_ms']for x in measured)/(12*96)
  strata=[]
  for first in(0,1):
   selected=[x for x in measured if x['first']==first];assert len(selected)==6
   strata.append(dict(first_arm=first,latency_delta_percent=(sum(x['paired_ms']for x in selected)/sum(x['native_ms']for x in selected)-1)*100))
  result[str(m)]=dict(all_pairs=rows,native_ms_per_call=native,paired_ms_per_call=paired,latency_delta_percent=(paired/native-1)*100,
   improving_pairs=sum(x['paired_ms']<x['native_ms']for x in measured),measured_pairs=12,order_strata=strata)
 return result

def loaded(root,p,subdir='loaded-images'):
 image=root/subdir;report=json.loads((image/'loaded-codeobjects.json').read_text())
 assert report['passed']is True and type(report['memory_objects_observed'])is int and report['memory_objects_observed']>=1
 assert len(report['targets'])==2 and{x['name']for x in report['targets']}=={'parent','candidate'}
 assert set(p['loaded_images'])=={'parent','candidate'}
 result={}
 for role in('parent','candidate'):
  want=p['loaded_images'][role];value=(image/('expected-'+role+'.hsaco')).read_bytes();actual=(image/('loaded-'+role+'-storage.hsaco')).read_bytes();entry=next(x for x in report['targets']if x['name']==role)
  assert len(value)==want['bytes']==entry['expected_prefix_bytes']and hashlib.sha256(value).hexdigest()==want['sha256']
  assert len(value)<=len(actual)==entry['loaded_storage_bytes']<=64*1024*1024 and actual[:len(value)]==value
  result[role]=dict(expected_sha256=want['sha256'],actual_storage_sha256=hashlib.sha256(actual).hexdigest(),actual_storage_bytes=len(actual))
 assert result['parent']['expected_sha256']==result['candidate']['expected_sha256'],'Both compared numerical entries must be in the audited complete module'
 return result

def check(root,want,*,component_schema='synapse-lie.q8-k-row-pairs-component.v1',candidate_threads=64,candidate_rows=2,conditioned=False,transcript_name='fixture.jsonl',loaded_subdir='loaded-images'):
 root=Path(root);raw=(root/'plan.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==want
 p=json.loads(raw);assert p['schema']==component_schema
 logs=[json.loads(x)for x in(root/transcript_name).read_text().splitlines()]
 assert len(logs)==79 and all(any(k in x for k in('case','graph_bank','graph_node','graph_edge','timing_round','complete'))for x in logs)
 assert logs[-1]==dict(complete=True,cases=13,records=103,graph_replays=3,refusals=21,timed_complete_arrays=168,closed=True,archive_closed=True,model_inference=False)
 cases=[x for x in logs if 'case'in x];assert len(cases)==13
 for i,row in enumerate(cases):
  assert set(row)=={'case','m','changed_graph','fp64_max_abs'}and row['case']==i and row['m']==([16384]*5+[13312]*5+[16384]*3)[i]and row['changed_graph']==(i>=10)
  assert type(row['fp64_max_abs'])in(int,float)and math.isfinite(row['fp64_max_abs'])and row['fp64_max_abs']>=0
 result=arrays(root/'arrays.bin.gz');result.update(passed=True,graph_contract=graph_contract(logs,p['graph_symbols'],candidate_threads,candidate_rows),timing=timing(logs,conditioned),loaded_codeobjects=loaded(root,p,loaded_subdir),model_inference=False,quality_assessed=False)
 return result

if __name__=='__main__':
 import sys,traceback
 root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
 try:
  p=json.loads((root/'plan.json').read_text());assert hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()==want
  for name,digest in p['staged_sha256'].items():
   with(root/name).open('rb')as f:assert hashlib.file_digest(f,'sha256').hexdigest()==digest,name
  assert json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0
  out.update(check(root,want),passed=True)
 except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
 (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
