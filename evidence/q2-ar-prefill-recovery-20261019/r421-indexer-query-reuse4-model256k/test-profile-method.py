# SPDX-License-Identifier: MIT
"""Check the two/four oracle using hash-bound selected traces and CPU defects."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import tempfile

H=Path(__file__).resolve().parent
E=H.parent
load=lambda path:json.loads(Path(path).read_text())
spec=importlib.util.spec_from_file_location('reuse4_profile',H/'profile-review.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
p=load(H/'draft.json')
actual=[];by_depth={}
for folder,indices in [('r407-indexer-carry-normal256k',(1,3,5)),('r416-hc-moe-rounded-sums-model256k',(0,2,4))]:
 prior=E/folder;plan=load(prior/'window-plan.json');run=prior/plan['label']
 verified=load(prior/'verification.json');strong=load(run/'strong-closure.json')
 assert verified['passed']and verified['external_passed']and m.sha(run/'strong-closure.json')==verified['strong_sha256']
 for index,depth in zip(indices,(8192,16384,262144),strict=True):
  case=plan['cases'][index]
  files=list((run/(str(index)+'-'+case+'-profile')).rglob('*_kernel_trace.csv'));assert len(files)==1
  path=files[0];assert m.sha(path)==strong['artifact_hashes'][str(path.relative_to(run))]
  proof=m.trace_check(path,False,p,depth)
  assert proof['native_score_calls']==96 and proof['two_query_score_calls']==48*(depth//2048-3)
  assert proof['four_query_score_calls']==0
  current=[chunk['normalized_all_kernel_geometry']for chunk in proof['chunks']]
  if depth in by_depth:assert by_depth[depth]==current,('Reference geometry differs',depth)
  else:by_depth[depth]=current
  actual.append({key:proof[key]for key in ('path','sha256','depth','native_score_calls','two_query_score_calls','four_query_score_calls','native_mark_calls')})


def fixture(depth,candidate):
 rows=[]
 def add(name,grid_x=256,grid_y=1):
  index=len(rows)
  rows.append(dict(Agent_Id='CPU-fixture',Dispatch_Id=str(index),Start_Timestamp=str(index*20),End_Timestamp=str(index*20+17),
   Kernel_Name=name,Workgroup_Size_X='256',Workgroup_Size_Y='1',Workgroup_Size_Z='1',Grid_Size_X=str(grid_x),Grid_Size_Y=str(grid_y),Grid_Size_Z='1'))
 for chunk in range(depth//2048):
  add('lie::CPUFixture::EmbedKernel(unsigned int)',2048*256)
  for _ in range(48):add(p['feature_iq2_kernel']if chunk<4 else p['native_iq2_kernel'])
  for _ in range(46):add('CPU fixture preserved HC',2048*256)
  if chunk:
   selected=chunk>=3
   for _ in range(48):
    scorer=(p['candidate_score']if candidate else p['control_score'])if selected else p['native_score']
    width=(128 if candidate else 256)if selected else 512
    add(scorer,width*256,257);add(p['native_mark'],512*256)
 add('lie::CPUFixture::EmbedKernel(unsigned int)')
 add('CPU fixture decode guard')
 return rows


rejections=[];valid=[]
with tempfile.TemporaryDirectory(prefix='lie-r421-profile-')as tmp:
 path=Path(tmp)/'trace.csv'
 def check(rows,candidate=False,depth=8192):
  with path.open('w',newline='')as stream:
   writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
  return m.trace_check(path,candidate,p,depth)
 def reject(name,fn):
  try:fn()
  except(AssertionError,ValueError,KeyError):rejections.append(name)
  else:raise AssertionError('Accepted invalid profile: '+name)
 for depth in (8192,16384,262144):
  control=check(fixture(depth,False),False,depth)
  candidate=check(fixture(depth,True),True,depth)
  ledger=m.compare_profiles(control,candidate)
  assert ledger['closure_residual_ns']==0 and not ledger['performance_assessed']
  assert control['two_query_score_calls']==candidate['four_query_score_calls']==48*(depth//2048-3)
  assert control['four_query_score_calls']==candidate['two_query_score_calls']==0
  valid.append(dict(depth=depth,complete_operators_per_arm=(depth//2048-1)*48,synthetic_CPU_fixture=True,closure_residual_ns=0))
 a,b=fixture(8192,False),fixture(8192,True)
 si=next(i for i,row in enumerate(a)if row['Kernel_Name']==p['native_score'])
 ti=next(i for i,row in enumerate(a)if row['Kernel_Name']==p['control_score'])
 fi=next(i for i,row in enumerate(b)if row['Kernel_Name']==p['candidate_score'])
 mi=next(i for i,row in enumerate(a)if row['Kernel_Name']==p['native_mark'])
 cases=[('duplicate dispatch',a,1,'Dispatch_Id','0',False),('empty interval',a,0,'End_Timestamp','0',False),
  ('embed grid remainder',a,0,'Grid_Size_X','524289',False),
  ('four in two control',a,ti,'Kernel_Name',p['candidate_score'],False),
  ('two in four candidate',b,fi,'Kernel_Name',p['control_score'],True),
  ('missing four score',b,fi,'Kernel_Name','missing score',True),
  ('two before8K',a,si,'Kernel_Name',p['control_score'],False),
  ('four before8K',b,si,'Kernel_Name',p['candidate_score'],True),
  ('native after8K',a,ti,'Kernel_Name',p['native_score'],False),
  ('missing mark',a,mi,'Kernel_Name','missing mark',False),
  ('native score grid X',a,si,'Grid_Size_X','65536',False),
  ('native score grid Y',a,si,'Grid_Size_Y','256',False),
  ('two score grid X',a,ti,'Grid_Size_X','32768',False),
  ('four score grid X',b,fi,'Grid_Size_X','65536',True),
  ('four score grid Y',b,fi,'Grid_Size_Y','258',True),
  ('score workgroup',a,si,'Workgroup_Size_X','128',False),
  ('mark grid X',a,mi,'Grid_Size_X','65536',False),('mark grid Y',a,mi,'Grid_Size_Y','2',False),
  ('missing current IQ2',a,1,'Kernel_Name','missing feature',False),
  ('native IQ2 early',a,1,'Kernel_Name',p['native_iq2_kernel'],False),
  ('two in decode',a,len(a)-1,'Kernel_Name',p['control_score'],False),
  ('four in decode',b,len(b)-1,'Kernel_Name',p['candidate_score'],True),
  ('feature in decode',a,len(a)-1,'Kernel_Name',p['feature_iq2_kernel'],False),
  ('second decode embedding',a,len(a)-1,'Kernel_Name','lie::CPUFixture::EmbedKernel(unsigned int)',False),
  ('prefill after decode',a,len(a)-2,'Grid_Size_X','524288',False)]
 for label,source,index,key,value,arm in cases:
  wrong=copy.deepcopy(source);wrong[index][key]=value
  reject(label,lambda rows=wrong,selected=arm:check(rows,selected))
 late=fixture(16384,False);index=next(i for i,row in enumerate(late)if row['Kernel_Name']==p['native_iq2_kernel'])
 for label,name in [('unqualified late feature',p['feature_iq2_kernel']),('missing late native IQ2','missing IQ2')]:
  wrong=copy.deepcopy(late);wrong[index]['Kernel_Name']=name
  reject(label,lambda rows=wrong:check(rows,False,16384))
 wrong=copy.deepcopy(a);wrong[si]['Kernel_Name'],wrong[mi]['Kernel_Name']=wrong[mi]['Kernel_Name'],wrong[si]['Kernel_Name']
 reject('broken score/mark adjacency',lambda:check(wrong))
 reject('unqualified depth',lambda:check(a,False,264192))
 reject('partial depth',lambda:check(a,False,8193))
 reject('non-bool arm',lambda:check(a,1))
 control,candidate=check(a),check(b,True)
 for label,change in [('incomplete target ledger',lambda q:q.__setitem__('target_ns',q['target_ns']+1)),
  ('incomplete span ledger',lambda q:q['prefill'].__setitem__('span_ns',q['prefill']['span_ns']+1)),
  ('foreign dispatch',lambda q:q['normalized_prefill_counts'].__setitem__('foreign',1)),
  ('changed decode',lambda q:q['decode_counts'].__setitem__('foreign',1)),
  ('different normalized target geometry',lambda q:q['chunks'][1]['target_geometry'][0].__setitem__(3,1))]:
  wrong=copy.deepcopy(candidate);change(wrong);reject(label,lambda proof=wrong:m.compare_profiles(control,proof))
 wrong=copy.deepcopy(b);index=next(i for i,row in enumerate(wrong)if row['Kernel_Name']=='CPU fixture preserved HC')
 wrong[index]['Grid_Size_X']='262144'
 changed=check(wrong,True)
 reject('unrelated kernel launch geometry',lambda:m.compare_profiles(control,changed))
out=dict(passed=True,GPU_used=False,actual_hash_bound_profiles=actual,actual_selected_two_query_profiles=6,
 baseline_geometry_repeat_verified=True,valid_CPU_profiles=valid,rejecting_controls=len(rejections),rejections=rejections,
 profile_source_sha256=m.sha(H/'profile-review.py'),new_four_query_model_launch_proven=False)
(H/'profile-method-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,actual_profiles=len(actual),rejecting_controls=len(rejections),GPU_used=False)))
