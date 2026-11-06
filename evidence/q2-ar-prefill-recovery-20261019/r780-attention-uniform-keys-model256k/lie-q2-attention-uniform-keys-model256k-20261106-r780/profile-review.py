# SPDX-License-Identifier: MIT
"""Exact early/late compact-tag attention launch oracle and complete profiled-delta closure."""
import collections,csv,hashlib
from pathlib import Path
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def totals(rows):
 assert rows
 total=sum(b-a for a,b,_ in rows);union=0;latest=None
 for a,b in sorted((a,b)for a,b,_ in rows):
  if latest is None or a>latest:union+=b-a;latest=b
  elif b>latest:union+=b-latest;latest=b
 span=max(b for _,b,_ in rows)-min(a for a,_,_ in rows)
 assert 0<union<=total and span>=union
 return dict(kernel_ns=total,union_ns=union,span_ns=span,gap_ns=span-union,overlap_ns=total-union)
def duration_map(rows):
 out=collections.Counter()
 for a,b,row in rows:out[row['Kernel_Name']]+=b-a
 return dict(out)
def geometry(row):
 return [int(row[k])for k in ('Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z')]
def trace_check(path,candidate,plan,depth):
 assert type(candidate)is bool and type(depth)is int and depth==262144
 native,private=plan['native_attention_kernel'],plan['candidate_attention_kernel']
 dense,early=plan['native_dense_kernel'],plan['native_early_kernel']
 private_early=plan['candidate_early_kernel']
 assert len(set([native,private,dense,early,private_early]))==5
 events=[];seen=set()
 with Path(path).open()as stream:
  for row in csv.DictReader(stream):
   key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
   a,b=int(row['Start_Timestamp']),int(row['End_Timestamp']);assert 0<=a<b and row['Kernel_Name']
   events.append((a,b,row))
 chunks=[];decode=[];phase=None;embeds=0
 for a,b,row in sorted(events,key=lambda x:(x[0],x[1])):
  if '::EmbedKernel('in row['Kernel_Name']:
   grid=int(row['Grid_Size_X']);assert grid%256==0
   if grid//256==2048:
    assert phase!='decode';chunks.append([]);phase='prefill'
   else:
    assert grid//256==1 and len(chunks)==128;phase='decode';embeds+=1
  if phase=='prefill':chunks[-1].append((a,b,row))
  elif phase=='decode':decode.append((a,b,row))
 assert len(chunks)==128 and embeds==1 and decode
 assert not any(any(stem in row['Kernel_Name']for stem in ('WmmaQkTaggedAttentionKernel','WmmaTaggedUniformKeysKernel'))for _,_,row in decode)
 proofs=[];target=[];normalized=collections.Counter()
 for index,rows in enumerate(chunks):
  start=index*2048;late=start>=65536
  selected=dense if index==0 else (private if late else private_early)if candidate else(native if late else early)
  counts=collections.Counter(row['Kernel_Name']for _,_,row in rows)
  attn={n:c for n,c in counts.items()if 'WmmaCausalAttentionKernel' in n or 'WmmaQkTaggedAttentionKernel' in n or 'WmmaTaggedUniformKeysKernel' in n}
  assert attn=={selected:12},'Wrong/missing attention variant or phase boundary'
  shapes=[];geometry_counts=collections.Counter()
  for a,b,row in rows:
   name=row['Kernel_Name'];shape=geometry(row)
   if name==selected:
    assert shape==([256,1,1,32768,12,1]if index==0 else[256,1,1,131072,2,1])
    shapes.append(shape)
    if index>0:target.append((a,b,row));name=native if late else early
   geometry_counts[(name,tuple(shape))]+=1
  norm=counts.copy()
  if index>0 and candidate:assert norm.pop(selected)==12;norm[native if late else early]=12
  normalized.update(norm)
  proofs.append(dict(frontier=start+2048,start_pos=start,late_V=late,
   complete_chunk_selected=index>0 and candidate,native_dense_calls=counts[dense],
   native_early_calls=counts[early],native_late_calls=counts[native],chunk_specialized_calls=counts[private]+counts[private_early],specialized_early_calls=counts[private_early],
   target_calls=12 if index>0 else 0,normalized_prefill_counts=dict(norm),target_geometry=shapes,
   normalized_all_kernel_geometry=[[name,*shape,count]for(name,shape),count in sorted(geometry_counts.items())],
   target_ns=sum(b-a for a,b,row in rows if index>0 and row['Kernel_Name']==selected)))
 prefill=[row for chunk in chunks for row in chunk]
 assert len(target)==1524
 assert sum(x['native_dense_calls']for x in proofs)==12
 assert sum(x['native_early_calls']+x['specialized_early_calls']for x in proofs)==372
 return dict(path=str(path),sha256=sha(path),depth=depth,candidate=candidate,chunks=proofs,actual_prefill_chunks=128,
  normalized_prefill_counts=dict(normalized),prefill_counts=dict(collections.Counter(r['Kernel_Name']for _,_,r in prefill)),
  decode_counts=dict(collections.Counter(r['Kernel_Name']for _,_,r in decode)),prefill_durations_ns=duration_map(prefill),
  target_durations_ns=duration_map(target),target_ns=sum(b-a for a,b,_ in target),target_calls=len(target),
  prefill=totals(prefill),decode=totals(decode),actual_complete_chunk_launch_verified=candidate,
  first_candidate_frontier=4096 if candidate else None,performance_assessed=False)
def compare_profiles(control,candidate):
 assert not control['candidate']and candidate['candidate']and control['depth']==candidate['depth']==262144
 assert control['normalized_prefill_counts']==candidate['normalized_prefill_counts']
 assert control['decode_counts']==candidate['decode_counts']
 for a,b in zip(control['chunks'],candidate['chunks'],strict=True):
  for key in ('frontier','start_pos','late_V','normalized_prefill_counts','target_geometry','normalized_all_kernel_geometry'):
   assert a[key]==b[key],('Unrelated dispatch/geometry changed',key)
 arms=[]
 for profile in (control,candidate):
  values=dict(profile['prefill_durations_ns'])
  for name,value in profile['target_durations_ns'].items():assert values[name]>=value;values[name]-=value
  values={k:v for k,v in values.items()if v};values['Attention complete early/late sparse']=profile['target_ns'];arms.append(values)
 delta={name:arms[1].get(name,0)-arms[0].get(name,0)for name in sorted(set(arms[0])|set(arms[1]))}
 differences={k:candidate['prefill'][k]-control['prefill'][k]for k in ('kernel_ns','union_ns','span_ns','gap_ns','overlap_ns')}
 assert sum(delta.values())==differences['kernel_ns']
 residual=differences['kernel_ns']-differences['overlap_ns']+differences['gap_ns']-differences['span_ns']
 assert residual==0
 return dict(depth=262144,kernel_delta_ns=delta,interval_deltas_ns=differences,
  closure_residual_ns=residual,complete_operator=True,performance_assessed=False)
