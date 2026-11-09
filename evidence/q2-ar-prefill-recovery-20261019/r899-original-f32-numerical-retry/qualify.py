# SPDX-License-Identifier: MIT
import ast,copy,hashlib,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('retry_scope',H/'window-runner.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
p=json.loads((H/'validation-fixture.json').read_bytes());m.validate(p)
refused=[]
for key,bad in [('label','wrong'),('GPU_masked',True),('model_inference',True),('future_grant',True),('leases',['x']),('ports',[8000]),('cpu_limit_mc',110000),('numerical_client_sha256','0'*64),('new_host_compile_or_link',False),('case_specs',[]),('profiled_case_indices',[]),('performance_assessed',True)]:
 q=copy.deepcopy(p);q[key]=bad
 try:m.validate(q)
 except AssertionError:refused.append(key)
 else:raise AssertionError('Bad retry scope accepted: '+key)
assert len(refused)==12
prior=H.parent/'r898-original-f32-numerical'
assert (H/'owned-helpers.py').read_bytes()==(prior/'owned-helpers.py').read_bytes()
def functions(path):
 return {n.name:ast.dump(n,include_attributes=False)for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)}
a=functions(H/'review.py');b=functions(prior/'review.py')
assert all(a[n]==b[n]for n in b if n!='check')
assert len(p['numerical_client_commands'])==2
compile,link=p['numerical_client_commands']
assert compile['name']=='compile'and link['name']=='link'
assert compile['argv'][0]=='/usr/bin/cc'and '-std=c17'in compile['argv']
assert compile['argv'][compile['argv'].index('-c')+1]=='<ROOT>/qwen_f32_stack_gpu.c'
assert '-Wl,--dependency-file=<ROOT>/build/link.d'in link['argv']
assert p['original_model_payload_bytes_read']==0 and p['catalog_read_limit_bytes']==0
names=['window-runner.py','core-case.py','review.py','build-client.py','build-method.py','hip_codeobjects.py','qwen_f32_stack_gpu.c','qwen_f32_stack_oracle.h','owned-helpers.py','launch-window.py','drive-window.py','collect.py','external-check.py','safe-extraction.py']
for name in names:
 if name.endswith('.py'):ast.parse((H/name).read_text())
result=dict(passed=True,CPU_only=True,new_GPU_work=False,new_scope_mutations_refused=refused,original_lifecycle_helpers_exact=True,original_array_oracle_functions_exact=True,one_C17_compile_and_one_link=True,no_new_numerical_HIP_translation=True,source_sha256={n:hashlib.sha256((H/n).read_bytes()).hexdigest()for n in names},future_grant=False)
(H/'scope-method-checks.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,new_scope_refusals=len(refused),GPU_used=False)))
