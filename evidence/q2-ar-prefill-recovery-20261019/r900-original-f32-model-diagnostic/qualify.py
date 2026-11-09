# SPDX-License-Identifier: MIT
"""Only the new scope/F32-census/loaded-byte controls; no model or GPU work."""
import ast,copy,hashlib,importlib.util,json,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
load=lambda name,path:importlib.util.module_from_spec(importlib.util.spec_from_file_location(name,path))
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
m=module('model_scope',H/'window-runner.py');review=module('F32_model_review',H/'review.py')
p=json.loads((H/'validation-fixture.json').read_bytes());m.validate(p)
refused=[]
for key,bad in [('label','wrong'),('model_inference',False),('GPU_masked',True),('future_grant',True),('leases',['x']),('ports',[8000]),('cpu_limit_mc',110000),('model_client_sha256','0'*64),('new_host_compile_or_link',True),('case_specs',[]),('performance_assessed',True)]:
 q=copy.deepcopy(p);q[key]=bad
 try:m.validate(q)
 except AssertionError:refused.append(key)
 else:raise AssertionError('Wrong model scope accepted: '+key)
assert len(refused)==11
base={'Start_Timestamp':'1','End_Timestamp':'2','Workgroup_Size_X':'128'}
small='void SmallGemmKernel<(WeightType)0, 1u, false>()'
rows=[dict(base,Kernel_Name=small,Grid_Size_X='16512')for _ in range(192)]
rows += [dict(base,Kernel_Name=small,Grid_Size_X='3072')for _ in range(144)]
rows += [dict(base,Kernel_Name='Cijk_Alik_Bljk_SB_MT32',Grid_Size_X='1')]
assert review.small_trace(rows,False)[:3]==(192,144,0)
refused_traces=[]
changes={
 'empty':[],
 'F16':[{**x,'Kernel_Name':x['Kernel_Name'].replace('WeightType)0','WeightType)1')}for x in rows],
 'wrong_alpha_grid':[{**x,'Grid_Size_X':'3073'if x['Grid_Size_X']=='3072'else x['Grid_Size_X']}for x in rows],
 'missing_router':rows[1:],
 'extra_router':[rows[0],*rows],
 'missing_BLAS':rows[:-1],
 'invalid_interval':[{**x,'End_Timestamp':'1'}for x in rows],
}
for key,wrong in changes.items():
 try:review.small_trace(wrong,False)
 except AssertionError:refused_traces.append(key)
 else:raise AssertionError('Wrong F32 trace accepted: '+key)
assert len(refused_traces)==7
with tempfile.TemporaryDirectory(prefix='lie-f32-image-')as directory:
 d=Path(directory);expected=b'\x7fELF'+bytes(range(64))
 report=dict(passed=True,memory_objects_observed=1,targets=[dict(name=name,expected_prefix_bytes=len(expected),loaded_storage_bytes=len(expected))for name in('parent','candidate')])
 for name in('parent','candidate'):
  (d/('expected-'+name+'.hsaco')).write_bytes(expected)
  (d/('loaded-'+name+'-storage.hsaco')).write_bytes(expected)
 (d/'loaded-codeobjects.json').write_text(json.dumps(report));review.loaded_small(d,expected)
 (d/'loaded-candidate-storage.hsaco').write_bytes(expected[:-1]+b'\xff')
 try:review.loaded_small(d,expected)
 except AssertionError:loaded_corruption=True
 else:raise AssertionError('Wrong complete loaded image accepted')
assert (H/'owned-helpers.py').read_bytes()==(H.parent/'r899-original-f32-numerical-retry/owned-helpers.py').read_bytes()
for path in H.glob('*.py'):ast.parse(path.read_text())
names=sorted(set(p['staged_sha256'])|{'launch-window.py','drive-window.py','collect.py','external-check.py','safe-extraction.py'})
result=dict(passed=True,CPU_only=True,new_GPU_work=False,new_scope_mutations_refused=refused,
 new_wrong_F32_traces_refused=refused_traces,complete_loaded_image_corruption_refused=loaded_corruption,
 original_lifecycle_helpers_exact=True,unchanged_host_event_guard_sha256=sha(H/'q8-weight-hint-normal-model-gates.py'),
 source_sha256={n:sha(H/n)for n in names if n.endswith('.py')},future_grant=False)
(H/'scope-method-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,scope_refusals=11,trace_refusals=7,loaded_byte_refusals=1,GPU_used=False)))
