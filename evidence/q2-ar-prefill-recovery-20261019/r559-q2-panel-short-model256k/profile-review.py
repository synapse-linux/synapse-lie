# SPDX-License-Identifier: MIT
"""Actual one-time packing and per-chunk panel/native GPU launch oracle."""
import collections,csv,hashlib
from pathlib import Path
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def totals(rows):
 assert rows
 total=sum(end-start for start,end,_ in rows);union=0;latest=None
 for start,end in sorted((start,end)for start,end,_ in rows):
  if latest is None or start>latest:union+=end-start;latest=end
  elif end>latest:union+=end-latest;latest=end
 span=max(end for _,end,_ in rows)-min(start for start,_,_ in rows)
 assert 0<union<=total and span>=union
 return dict(kernel_ns=total,union_ns=union,span_ns=span,gap_ns=span-union,overlap_ns=total-union)
def duration_map(rows):
 result=collections.Counter()
 for start,end,row in rows:result[row['Kernel_Name']]+=end-start
 return dict(result)
def geometry(row):
 return[int(row[k])for k in ['Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z']]
def trace_check(path,candidate,plan,depth):
 assert type(candidate)is bool and type(depth)is int and depth==262144
 assert plan['panel_context_scope']==[2048,8192]
 native=plan['kernel_names']['parent'];panel=plan['kernel_names']['candidate'];pack=plan['kernel_names']['pack']
 assert len({native,panel,pack})==3
 events=[];seen=set()
 with Path(path).open()as stream:
  for row in csv.DictReader(stream):
   key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
   start,end=int(row['Start_Timestamp']),int(row['End_Timestamp']);assert 0<=start<end and row['Kernel_Name']
   events.append((start,end,row))
 chunks=[];decode=[];preparation=[];phase=None;embeds=0
 for start,end,row in sorted(events,key=lambda x:(x[0],x[1])):
  if '::EmbedKernel('in row['Kernel_Name']:
   grid=int(row['Grid_Size_X']);assert grid%256==0
   if grid//256==2048:assert phase!='decode';chunks.append([]);phase='prefill'
   else:assert grid//256==1 and len(chunks)==depth//2048;phase='decode';embeds+=1
  if phase=='prefill':chunks[-1].append((start,end,row))
  elif phase=='decode':decode.append((start,end,row))
  else:preparation.append((start,end,row))
 assert len(chunks)==depth//2048 and embeds==1 and decode
 packs=[x for x in preparation if x[2]['Kernel_Name']==pack]
 assert len(packs)==(48 if candidate else 0),'Wrong one-time pack count'
 for _,_,row in packs:assert geometry(row)==[256,1,1,2621440,1,1],'Wrong full512expert packing grid'
 assert all(x[2]['Kernel_Name']not in (native,panel)for x in preparation)
 assert all(x[2]['Kernel_Name']not in (native,panel,pack)for x in decode),'Prefill-only consumer/pack entered ordinary decode'
 proofs=[];target=[];normalized=collections.Counter()
 for index,rows in enumerate(chunks):
  frontier=2048*(index+1);counts=collections.Counter(row['Kernel_Name']for _,_,row in rows)
  panel_selected=candidate and 2048<=frontier<=8192
  selected=panel if panel_selected else native
  assert counts[selected]==48 and counts[native if panel_selected else panel]==0 and counts[pack]==0,'Wrong/missing per-layer consumer at '+str(frontier)
  assert not any('RoutedQ2WeightPanelKernel'in n and n!=panel for n in counts)
  shape_counts=collections.Counter();local=[]
  for start,end,row in rows:
   name=row['Kernel_Name'];shape=geometry(row)
   if name in (native,panel):
    assert shape[:4]==[256,1,1,5120]and shape[4]>0 and shape[5]==1,'Wrong consumer geometry'
    target.append((start,end,row));local.append((start,end,row));name=native
   shape_counts[(name,tuple(shape))]+=1
  norm=counts.copy()
  if panel_selected:assert norm.pop(panel)==48;norm[native]=48
  normalized.update(norm)
  proofs.append(dict(frontier=frontier,panel_selected=panel_selected,native_calls=counts[native],panel_calls=counts[panel],
   target_calls=len(local),normalized_prefill_counts=dict(norm),
   normalized_all_kernel_geometry=[[name,*shape,count]for(name,shape),count in sorted(shape_counts.items())],
   target_ns=sum(end-start for start,end,_ in local)))
 assert sum(x['panel_calls']for x in proofs)==(192 if candidate else 0)
 assert sum(x['native_calls']for x in proofs)==(5952 if candidate else 6144)
 prefill=[row for chunk in chunks for row in chunk]
 return dict(path=str(path),sha256=sha(path),depth=depth,candidate=candidate,chunks=proofs,
  actual_prefill_chunks=len(chunks),one_time_pack_calls=len(packs),one_time_pack_ns=sum(end-start for start,end,_ in packs),
  preparation_counts=dict(collections.Counter(x[2]['Kernel_Name']for x in preparation)),
  preparation_durations_ns=duration_map(preparation),normalized_prefill_counts=dict(normalized),
  prefill_counts=dict(collections.Counter(row['Kernel_Name']for _,_,row in prefill)),
  decode_counts=dict(collections.Counter(row['Kernel_Name']for _,_,row in decode)),
  prefill_durations_ns=duration_map(prefill),target_durations_ns=duration_map(target),
  target_ns=sum(end-start for start,end,_ in target),target_calls=len(target),prefill=totals(prefill),decode=totals(decode),
  actual_panel_launch_verified=candidate,performance_assessed=False)
def compare_profiles(control,candidate):
 assert not control['candidate']and candidate['candidate']and control['depth']==candidate['depth']==262144
 assert control['one_time_pack_calls']==0 and candidate['one_time_pack_calls']==48
 assert control['normalized_prefill_counts']==candidate['normalized_prefill_counts']
 assert control['decode_counts']==candidate['decode_counts']
 for a,b in zip(control['chunks'],candidate['chunks'],strict=True):
  assert a['frontier']==b['frontier']and a['normalized_prefill_counts']==b['normalized_prefill_counts']
  assert a['normalized_all_kernel_geometry']==b['normalized_all_kernel_geometry'],'Unrelated launch shape changed'
 arms=[]
 for profile in [control,candidate]:
  values=dict(profile['prefill_durations_ns'])
  for n,v in profile['target_durations_ns'].items():assert values[n]>=v;values[n]-=v
  values={n:v for n,v in values.items()if v};values['Q2 down complete consumer']=profile['target_ns'];arms.append(values)
 delta={n:arms[1].get(n,0)-arms[0].get(n,0)for n in sorted(set(arms[0])|set(arms[1]))}
 difference={n:candidate['prefill'][n]-control['prefill'][n]for n in ['kernel_ns','union_ns','span_ns','gap_ns','overlap_ns']}
 assert sum(delta.values())==difference['kernel_ns']
 residual=difference['kernel_ns']-difference['overlap_ns']+difference['gap_ns']-difference['span_ns'];assert residual==0
 return dict(depth=262144,kernel_delta_ns=delta,interval_deltas_ns=difference,closure_residual_ns=residual,
  charged_once_candidate_pack_ns=candidate['one_time_pack_ns'],complete_operator=True,performance_assessed=False)
