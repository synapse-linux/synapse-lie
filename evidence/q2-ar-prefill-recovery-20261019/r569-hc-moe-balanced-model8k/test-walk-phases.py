# SPDX-License-Identifier: MIT
"""Reject incomplete/overlapping actual-walk phase records; CPU-only fixtures."""
import ast,copy,csv,hashlib,importlib.util,json,os,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;p=json.loads((H/'method-draft.json').read_text())
assert all(os.environ.get(k)=='-1'for k in ['ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
s=importlib.util.spec_from_file_location('walk_phase_reader',H/'profile-review.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
fields=['Agent_Id','Dispatch_Id','Kernel_Name','Start_Timestamp','End_Timestamp','Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z']
node=next(x for x in ast.parse((H/'test-method.py').read_text()).body if isinstance(x,ast.FunctionDef)and x.name=='trace_fixture')
scope=dict(fields=fields,p=p);exec(compile(ast.Module(body=[node],type_ignores=[]),'<synthetic trace builder>','exec'),scope);fixture=scope['trace_fixture']
rejected=[]
def reject(name,fn):
 try:fn()
 except(AssertionError,ValueError,KeyError):rejected.append(name)
 else:raise AssertionError('Accepted '+name)
with tempfile.TemporaryDirectory(prefix='CPU-walk-phases-',dir=H)as tmp:
 path=Path(tmp)/'trace.csv'
 def read(rows,on=True):
  with path.open('w',newline='')as f:w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
  return m.trace_check(path,on,p,8192)
 control=read(fixture(8192,False),False);candidate=read(fixture(8192,True))
 assert candidate['target_calls']==184 and candidate['actual_decode_embeds']==512
 assert candidate['prefill']['span_ns']==1884000,'PP must exclude the interleaved three TG128 spans'
 ledger=m.compare_profiles(control,candidate);assert len(ledger['frontier_phase_ledgers'])==8
 assert all(x['closure_residual_ns']==0 for x in ledger['frontier_phase_ledgers'])
 good=fixture(8192,True)
 def first_decode(q):return next(i for i,x in enumerate(q)if x['Kernel_Name']=='CPU::EmbedKernel('and x['Grid_Size_X']=='256')
 q=copy.deepcopy(good);q.pop(first_decode(q));reject('missing decode token',lambda:read(q))
 q=copy.deepcopy(good);q[first_decode(q)+1]['Kernel_Name']='CPU::EmbedKernel(';reject('extra decode token',lambda:read(q))
 q=copy.deepcopy(good);i=first_decode(q);q[i]['Start_Timestamp']=str(int(q[i-1]['End_Timestamp'])-10);reject('PP/decode overlap',lambda:read(q))
 q=copy.deepcopy(good);next(x for x in reversed(q)if x['Kernel_Name']==p['candidate_hc_moe_kernel'])['Kernel_Name']=p['native_hc_moe_kernel'];reject('last suffix fallback',lambda:read(q))
 q=copy.deepcopy(good);q[-1]['Kernel_Name']=p['candidate_hc_moe_kernel'];reject('prefill producer in final decode',lambda:read(q))
 q=copy.deepcopy(candidate);q['chunks'][-1]['decode_kernel_geometry'][0][-1]+=1;reject('last decode geometry',lambda:m.compare_profiles(control,q))
 q=copy.deepcopy(candidate);q['chunks'][-1]['decode']['span_ns']+=1;reject('last decode ledger',lambda:m.compare_profiles(control,q))
 q=copy.deepcopy(candidate);q['prefill']['span_ns']+=1;reject('aggregate PP ledger',lambda:m.compare_profiles(control,q))
 q=copy.deepcopy(candidate);q['chunks'][-1]['frontier']=6144;reject('wrong frontier',lambda:m.compare_profiles(control,q))
 q=copy.deepcopy(candidate);q['candidate']=False;reject('wrong arm',lambda:m.compare_profiles(control,q))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
out=dict(passed=True,CPU_only=True,GPU_used=False,synthetic=True,actual_model_evidence=False,
 correct4suffixes_512decode_embeds=True,interleaved_TG_excluded_from_PP_span=True,
 frontier_phase_ledgers=8,negative_controls=rejected,reader_sha256=sha(H/'profile-review.py'),test_sha256=sha(Path(__file__)))
(H/'walk-phase-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out),flush=True)
