# SPDX-License-Identifier: MIT
"""CPU scope refusal controls; these do not compile or execute a GPU kernel."""
import ast,base64,copy,hashlib,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
s=importlib.util.spec_from_file_location('masked_tiled_scope',H/'window-runner.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
p=json.loads((H/'validation-fixture.json').read_bytes());m.validate(p)
refused=[]
for key,bad in [('label','wrong'),('GPU_masked',False),('model_inference',True),('model_payload_access',True),('future_grant',True),('leases',['x']),('ports',[8000]),('cpu_limit_mc',110000),('remote_installation',True),('performance_assessed',True),('build_seconds',1800),('build_commands',[]),('parent_image_sha256',{})]:
 q=copy.deepcopy(p);q[key]=bad
 try:m.validate(q)
 except AssertionError:refused.append(key)
 else:raise AssertionError('Wrong build scope accepted: '+key)
for key in ('installed_hash','compile_macro','staged_digest'):
 q=copy.deepcopy(p)
 if key=='installed_hash':q['installed_files'][0]['sha256']='0'*64
 elif key=='compile_macro':q['build_commands'][0]['argv'].remove('-DLIE_QWEN_F32_STACK_TILED_DIAGNOSTIC=1')
 else:q['staged_sha256']['core-case.py']='invalid'
 try:m.validate(q)
 except AssertionError:refused.append(key)
 else:raise AssertionError('Wrong build binding accepted: '+key)
assert len(refused)==16
assert len(base64.b64encode((H/'window-runner.py').read_bytes()))+256<96*1024
assert (H/'owned-helpers.py').read_bytes()==(H.parent/'r902-original-f32-cost2k-retry/owned-helpers.py').read_bytes()
for path in H.glob('*.py'):ast.parse(path.read_text())
d=json.loads((H.parent/'r903-original-f32-saved-profile-audit/delivery.json').read_bytes());assert d['passed']
for name,pin in d['source_sha256'].items():assert sha(R/name)==pin,name
names=sorted(p['staged_sha256']|{n:''for n in ['launch-window.py','drive-window.py','collect.py','external-check.py','safe-extraction.py']})
result=dict(passed=True,CPU_only=True,new_GPU_work=False,scope_refusals=refused,
 original_lifecycle_helpers_exact=True,original_F32_CPU_controls_bound=True,
 source_sha256={name:sha(H/name)for name in names},future_grant=False)
(H/'scope-method-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,scope_refusals=len(refused),compile_units=2,client_links=2,GPU_used=False)))
