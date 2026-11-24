# SPDX-License-Identifier: MIT
"""Attribute authenticated saved model traces; no SSH, model read or GPU run."""
from collections import Counter
import csv,hashlib,importlib.util,json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=R/'evidence/q2-ar-prefill-recovery-20261019'
BASE=E/'r887-q8-normal-delivery-model-gates/lie-q8-normal-delivery-model-gates-20261108-r887'
F32=E/'r900-original-f32-model-diagnostic/lie-original-f32-model-diagnostic-20261109-r900'
TOOL=Path('/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def authenticate(root,digest,names):
 assert sha(root/'strong-closure.json')==digest
 strong=read(root/'strong-closure.json');assert strong['passed']
 for path in names:assert sha(root/path)==strong['artifact_hashes'][str(path)],str(path)
 return {str(x):sha(root/x)for x in names}

def main():
 assert sha(TOOL)=='ebd5d9961ac9170a7c76fa11ecf4bea105b7116b9e8e3c108ad64ca0b8a9c92d'
 taxonomy=load('qualified_saved_family_taxonomy',TOOL)
 reader=F32/'indexer-word-model-trace.py'
 source=load('qualified_saved_physical_phase_reader',reader)
 paths={'parent':next(BASE.rglob('*kernel_trace.csv')) if False else next((BASE/'0-profile-normal-ar-8192-profile').rglob('*kernel_trace.csv')),
        'original-f32':next((F32/'0-ar-profile').rglob('*kernel_trace.csv'))}
 roots={'parent':BASE,'original-f32':F32}
 pins={};profiles={};groups={};rows=[]
 for arm,root in roots.items():
  trace=paths[arm]
  names=[trace.relative_to(root)]
  if arm=='parent':names+=['0-profile-normal-ar-8192-case-review.json','indexer-word-model-trace.py']
  else:names+=['independent-review.json','indexer-word-model-trace.py']
  want='e8b18703f7b65fc8fdd3e7ff93b1856f2b8cdcd9e64918d9b44870d22561af55'if arm=='parent'else'72367b7c28d04e649d9fe4a485fe7fb0fa449b7e3743c6a54ccbf304365ee307'
  pins[arm]=authenticate(root,want,names)
  with trace.open()as f:raw=list(csv.DictReader(f))
  profile=source.check(raw,8192,4,False)
  if arm=='parent':assert profile==read(root/'0-profile-normal-ar-8192-case-review.json')['GPU_trace']['shared_phase_proof']
  else:
   c=read(root/'independent-review.json')['case_results'][0]
   assert c['mode']=='ar'and c['passed']and c['trace_sha256']==sha(trace)
  profiles[arm]=profile;groups[arm]={}
  for phase in ('prefill','decode'):
   part=profile[phase];counts=Counter();times=Counter()
   assert part['kernel_ns']==part['union_ns']and part['overlap_ns']==0
   assert part['span_ns']==part['union_ns']+part['gap_ns']
   for name,ns in part['durations_ns'].items():
    family=taxonomy.base_family(name);assert family and family!='Other'
    times[family]+=ns;counts[family]+=part['counts'][name]
   assert sum(times.values())==part['kernel_ns']
   for family,ns in times.most_common():rows.append(dict(arm=arm,phase=phase,family=family,calls=counts[family],kernel_ns=ns,share_percent=100*ns/part['kernel_ns']))
   groups[arm][phase]=dict(kernel_ns=part['kernel_ns'],span_ns=part['span_ns'],gap_ns=part['gap_ns'],calls=sum(part['counts'].values()),families=len(times),rows=len(raw),all_names_and_duration_accounted=True,top_families=[dict(family=k,kernel_ns=v,share_percent=100*v/part['kernel_ns'],calls=counts[k])for k,v in times.most_common(12)])
 target={}
 for arm,profile in profiles.items():
  for phase in ('prefill','decode'):
   p=profile[phase]
   names=[n for n in p['durations_ns']if ('Cijk_'in n and '_SB_'in n or 'SmallGemmKernel<'in n and 'WeightType)0,'in n)if arm=='original-f32'] if arm=='original-f32'else [n for n in p['durations_ns']if ('DenseF16GEMMKernel<64, 64, 2, 2, 4, 1,'in n if phase=='prefill'else 'SmallGemmKernel<'in n and 'WeightType)1,'in n)]
   assert names
   ns=sum(p['durations_ns'][n]for n in names);calls=sum(p['counts'][n]for n in names)
   target.setdefault(arm,{})[phase]=dict(symbols=names,kernel_ns=ns,calls=calls,share_percent=100*ns/p['kernel_ns'],geometry=[x for x in p['geometry']if x[0]in names])
 # Complete name-level ledgers close the recorded profile delta exactly.
 ledgers={}
 for phase in ('prefill','decode'):
  a,b=profiles['parent'][phase],profiles['original-f32'][phase]
  delta={n:b['durations_ns'].get(n,0)-a['durations_ns'].get(n,0)for n in sorted(set(a['counts'])|set(b['counts']))}
  total=b['kernel_ns']-a['kernel_ns'];assert sum(delta.values())==total
  span_delta=b['span_ns']-a['span_ns'];gap_delta=b['gap_ns']-a['gap_ns'];assert total+gap_delta==span_delta
  ledgers[phase]=dict(per_symbol_delta_ns=delta,kernel_delta_ns=total,gap_delta_ns=gap_delta,span_delta_ns=span_delta,closure_residual_ns=0)
 chunk_targets=[]
 for index in range(4):
  pair={}
  for arm,profile in profiles.items():
   p=profile['chunks'][index]['normalized'];families=Counter()
   for name,ns in p['durations_ns'].items():families[taxonomy.base_family(name)]+=ns
   selected=set(target[arm]['prefill']['symbols']);ns=sum(p['durations_ns'].get(n,0)for n in selected)
   pair[arm]=dict(all_kernel_ns=sum(p['durations_ns'].values()),target_kernel_ns=ns,target_calls=sum(p['counts'].get(n,0)for n in selected),top_families=[dict(family=k,kernel_ns=v)for k,v in families.most_common(8)])
  chunk_targets.append(dict(frontier=(index+1)*2048,**pair))
 result=dict(passed=True,saved_profile_only=True,new_GPU_run=False,new_model_read=False,
  inputs=pins,taxonomy_source_sha256=sha(TOOL),phase_reader_sha256=sha(reader),physical_prefix_tokens=8192,chunk_tokens=2048,AR_forwards=4,
  groups=groups,target_family_proxies=target,per_chunk=chunk_targets,profile_delta_ledgers=ledgers,
  phase_duration_closure_exact=True,unlabelled_other_duration_ns=0,
  profile_pair_is_fresh_matched_ABBA=False,profiled_8K_delta_closes_R902_unprofiled_2K=False,
  byte_bandwidth_or_hardware_ceiling_claimed=False,model_quality_assessed=False,future_grant=False)
 (H/'attribution.json').write_text(json.dumps(result,indent=2)+'\n')
 with(H/'families.csv').open('x',newline='')as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
 print(json.dumps(dict(passed=True,groups=groups,target_times={arm:{p:{k:v for k,v in x.items()if k in('calls','kernel_ns','share_percent')}for p,x in phases.items()}for arm,phases in target.items()},per_chunk=chunk_targets,new_GPU_run=False)))
 return 0
if __name__=='__main__':raise SystemExit(main())
