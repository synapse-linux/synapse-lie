# SPDX-License-Identifier: MIT
"""CPU refusal controls; actual GPU arrays/model/performance are separate."""
import ast,base64,copy,csv,hashlib,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
m=load('finite_final_scope',H/'window-runner.py');review=load('finite_final_review',H/'review.py');p=read(H/'validation-fixture.json');m.validate(p)
refused=[]
for key,bad in [('label','wrong'),('GPU_masked',True),('model_inference',False),('future_grant',True),('leases',['x']),('ports',[8000]),('cpu_limit_mc',110000),('new_host_compile_or_link',True),('new_numerical_GPU_compile',True),('performance_assessed',False),('case_specs',[]),('reused_inputs',{}),('model_clients',{}),('profile_argv',{}),('expected_candidate_image_sha256','0'*64)]:
 q=copy.deepcopy(p);q[key]=bad
 try:m.validate(q)
 except AssertionError:refused.append(key)
 else:raise AssertionError('Wrong final scope accepted: '+key)
q=copy.deepcopy(p);q['installed_files'][0]['sha256']='0'*64
try:m.validate(q)
except AssertionError:refused.append('installed_hash')
else:raise AssertionError('Wrong installed artifact accepted')
assert len(refused)==16
shapes=[]
for width in (96,513):
 row=dict(Kernel_Name=f'void lie::qwen_hip::f32_projection::F32StackTile32K32Kernel<{width}u>(float const*, float const*, float*)',Start_Timestamp='100',End_Timestamp='200',Workgroup_Size_X='256',Workgroup_Size_Y='1',Workgroup_Size_Z='1',Grid_Size_X=str((width+31)//32*256),Grid_Size_Y='64',Grid_Size_Z='1',LDS_Block_Size='8704',Scratch_Size='0')
 assert review.projection_shape(row)==width
 for key,bad in [('Kernel_Name','UnselectedKernel'),('End_Timestamp','50'),('Grid_Size_X','1024'),('Grid_Size_Y','1'),('Workgroup_Size_X','128'),('LDS_Block_Size','8448'),('Scratch_Size','4')]:
  changed=dict(row);changed[key]=bad
  try:review.projection_shape(changed)
  except (AssertionError,ValueError):shapes.append(str(width)+'/'+key)
  else:raise AssertionError('Wrong synthetic trace shape accepted: '+key)
assert len(shapes)==14
# Same unchanged C17 fixture/graph owner: three output epochs produce three
# actual dispatches, while body_calls==2 counts eager plus graph construction.
prior=H.parent/'r899-original-f32-numerical-retry/lie-original-f32-numerical-20261109-r899'
strong=read(prior/'strong-closure.json');assert sha(prior/'strong-closure.json')=='336b4a25b2b7c87978c15d3958edd3363f7ca0081fd70033c19dea79e89b139d'
trace=next((prior/'trace-22').rglob('*kernel_trace.csv'));assert strong['artifact_hashes'][str(trace.relative_to(prior))]==sha(trace)
with trace.open()as f:old_rows=list(csv.DictReader(f))
assert sum(x['Kernel_Name'].startswith('Cijk_')and'_SB_'in x['Kernel_Name']for x in old_rows)==3

assert (H/'array-review.py').read_bytes()==(H.parent/'r899-original-f32-numerical-retry/review.py').read_bytes()
assert (H/'model_walk_rates.py').read_bytes()==(H.parents[2]/'tools/qualification/model_walk_rates.py').read_bytes()
assert (H/'owned-helpers.py').read_bytes()==(H.parent/'r905-original-f32-tiled-build-retry/owned-helpers.py').read_bytes()
assert sha(H/'expected-candidate.hsaco')==p['expected_candidate_image_sha256']
assert sha(H/'expected-control.hsaco')==p['expected_small_image_sha256']
assert len(base64.b64encode((H/'window-runner.py').read_bytes()))+256<96*1024
for path in H.glob('*.py'):ast.parse(path.read_text())
names=sorted({n for n in p['staged_sha256']if n.endswith('.py')}|{'launch-window.py','drive-window.py','collect.py','external-check.py','safe-extraction.py'})
r=dict(passed=True,CPU_only=True,new_GPU_work=False,scope_mutations_refused=refused,synthetic_trace_shape_mutations_refused=shapes,synthetic_shapes_not_launch_evidence=True,original_FP64_oracle_byte_exact=True,retained_actual_three_epoch_dispatch_count=3,retained_dispatch_trace_sha256=sha(trace),original_rate_math_byte_exact=True,original_lifecycle_helpers_byte_exact=True,source_sha256={n:sha(H/n)for n in names},future_grant=False)
(H/'scope-method-checks.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(passed=True,scope_refusals=len(refused),synthetic_shape_refusals=len(shapes),GPU_used=False)))

# Re-evaluate exactly the saved actual arrays and native dispatch metadata, no GPU command.
saved_root=H.parent/'r906-original-f32-final-qualification/lie-original-f32-final-qualification-20261109-r906'
assert read(saved_root/'plan.json')['label']=='lie-original-f32-final-qualification-20261109-r906'
actual=review.numerical_saved(saved_root,p);assert actual['passed']
(H/'saved-numerical-replay.json').write_text(json.dumps(actual,indent=2)+'\n')
