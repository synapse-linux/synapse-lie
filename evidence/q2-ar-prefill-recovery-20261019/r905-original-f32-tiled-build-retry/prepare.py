# SPDX-License-Identifier: MIT
"""Reuse exact archived clients/recipes; add one HIP leaf and shared caller."""
import ast,hashlib,json,shlex,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
A=E/'r902-original-f32-cost2k-retry';old=json.loads((A/'window-plan.json').read_bytes())
B=E/'r897-original-f32-matched-build-kit/lie-original-f32-matched-build-20261109-r897'
N=E/'r899-original-f32-numerical-retry/lie-original-f32-numerical-20261109-r899'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert read(A/'verification.json')['passed']
label='lie-original-f32-tiled-build-20261109-r905';remote=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/label
for n in ('owned-helpers.py','launch-window.py','drive-window.py','collect.py','external-check.py','safe-extraction.py','hip_codeobjects.py'):
 source=(A/n).read_bytes()
 if n=='external-check.py':source=source.replace(old['label'].encode(),label.encode())
 if n in ('launch-window.py','collect.py'):source=source.replace(b'"GPU_masked": False, "model_inference": True',b'"GPU_masked": True, "model_inference": False').replace(b'GPU_masked=False, model_inference=True',b'GPU_masked=True, model_inference=False')
 (H/n).write_bytes(source)
for name,source in {'f32_projection.hip':'kernels/hip/qwen_flash/f32_projection.hip','matrix_runtime.cpp':'kernels/hip/qwen_flash/matrix_runtime.cpp','qwen_f32_projection.h':'include/lie/qwen_f32_projection.h','hip_qwen_f32_projection.h':'include/lie/hip_qwen_f32_projection.h'}.items():
 shutil.copyfile(R/source,H/name)
commands=read(E/'r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886/workspace/build/runtime/compile_commands.json')
recipes=[]
for name,ending in [('matrix','/matrix_runtime.cpp'),('leaf','/small.hip')]:
 row=next(x for x in commands if x['file'].endswith(ending));argv=shlex.split(row['command'])
 argv[argv.index('-o')+1]='<ROOT>/build/'+('matrix_runtime.o'if name=='matrix'else'f32_projection.o')
 argv[argv.index('-c')+1]='<ROOT>/'+('matrix_runtime.cpp'if name=='matrix'else'f32_projection.hip')
 argv[1:1]=['-I<ROOT>/build/include']
 argv+=['-MD','-MF','<ROOT>/build/'+name+'.d']
 if name=='matrix':argv+=['-DLIE_QWEN_F32_STACK_TILED_DIAGNOSTIC=1']
 else:argv+=['-fno-associative-math']
 recipes.append(dict(name=name,kind='compile',argv=argv,cwd=row['directory']))
model=next(x for x in read(B/'workspace/build/original-f32/commands.json')if x['name']=='link-captured')
numeric=next(x for x in read(N/'client-build-result.json')['commands']if x['name']=='link')
for name,row,output in [('captured',model,'synapse-lie-bench-captured'),('numerical',numeric,'qwen-f32-stack-gpu')]:
 argv=list(row['argv']);argv[1:1]=['<ROOT>/build/matrix_runtime.o','<ROOT>/build/f32_projection.o']
 argv[argv.index('-o')+1]='<ROOT>/build/'+output
 for index,value in enumerate(argv):
  if value.startswith('-Wl,--dependency-file='):argv[index]='-Wl,--dependency-file=<ROOT>/build/'+name+'-link.d'
  if value.startswith('-Wl,-Map='):argv[index]='-Wl,-Map=<ROOT>/build/'+name+'-link.map'
 recipes.append(dict(name=name,kind='link',argv=argv,cwd=row['cwd']))
installed={x['path']:dict(x)for x in old['installed_files']}
for part in ('actual_compile_dependency_sha256','actual_link_dependency_sha256'):
 for path,pin in read(N/'client-build-result.json')[part].items():
  installed.setdefault(path,dict(path=path,sha256=pin,bytes=1))
for x in read(E/'r886-q8-weight-hint-normal-build-retry/masked-build-plan.json')['installed_files']:
 if x['path'].startswith('/opt/rocm/llvm/'):installed[x['path']]=dict(x)
# This archive and numeric fixture object are local hash-verified collected inputs.
for local,path in [(B/'workspace/build/original-f32/libgufo_qwen38_flash_next.a',str(remote.parent/B.name/'workspace/build/original-f32/libgufo_qwen38_flash_next.a')),
 (N/'build/qwen_f32_stack_gpu.o',str(remote.parent/N.name/'build/qwen_f32_stack_gpu.o'))]:
 installed[path]=dict(path=path,bytes=local.stat().st_size,sha256=sha(local))
build=read(B/'workspace/build/build-result.json');n=read(N/'client-build-result.json')
p={key:old[key]for key in ('boot_id','registry_path','model_assets','normal_cache','lease_policy','leases','ports','cpu_limit_mc','min_memory_available_kib','runtime_min_memory_available_kib','min_disk_free_bytes')}
p.update(schema='lie.original-f32-tiled-build.v1',label=label,GPU_masked=True,model_inference=False,model_payload_access=False,
 remote_installation=False,normal_artifact_promoted=False,normal_default_changed=False,future_grant=False,
 build_seconds=900,review_seconds=300,whole_seconds=1500,performance_assessed=False,
 previous_registry_event=read(A/'external-check.json')['registry_tail'],previous_registry_sha256=None,
 installed_files=list(installed.values()),build_commands=recipes,
 built_clients=dict(captured='synapse-lie-bench-captured',numerical='qwen-f32-stack-gpu'),
 parent_image_sha256=dict(captured=build['arms']['original-f32']['clients']['captured']['embedded_image_sha256'],numerical=n['embedded_image_sha256']),
 source_commit=None,authorization_basis='Standing owner authorization for .157 optimization work. One GPU-masked C++20/HIP compile pair and two client links; no binary execution or model payload read. Original-F32 host loader and all retained numerical images remain unchanged; one diagnostic full-F32 leaf is added. No install, tuning, deployment, cleanup, quality/default promotion or future grant; fresh R902 retirement/registry/KFD/model/resource/thermal gates with owner-waived FD/ports.')
staged={'core-case.py','review.py','window-runner.py','owned-helpers.py','hip_codeobjects.py','f32_projection.hip','matrix_runtime.cpp','qwen_f32_projection.h','hip_qwen_f32_projection.h'}
source=(A/'window-runner.py').read_text().replace(old['label'],label)
tree=ast.parse(source);edits=[]
for node in tree.body:
 if isinstance(node,ast.Assign)and isinstance(node.targets[0],ast.Name)and node.targets[0].id in ('STAGED','INSTALLED'):
  key=node.targets[0].id;edits.append((node.lineno,node.end_lineno,key+' = '+repr(staged if key=='STAGED'else list(installed))+'\n'))
 if isinstance(node,ast.FunctionDef)and node.name=='validate':
  validate='''def validate(plan):
    fixed = FIXED
    for key,value in fixed.items():assert type(plan.get(key))is type(value)and plan[key]==value,key
    for key in ('local_inputs','staged_sha256','staged_sizes'):assert set(plan[key])==STAGED,key
    for name in STAGED:
        pin=plan['staged_sha256'][name]
        assert isinstance(pin,str)and len(pin)==64 and all(c in '0123456789abcdef'for c in pin)
        assert type(plan['staged_sizes'][name])is int and 0<plan['staged_sizes'][name]<=8*1024**2
    assert plan['staged_sha256']['owned-helpers.py']==hashlib.sha256(HELPER_SOURCE.encode()).hexdigest()
    assert {x['path']:x['sha256']for x in plan['installed_files']}==INSTALLED_PINS
    assert all(type(x['bytes'])is int and 0<x['bytes']<1024**3 for x in plan['installed_files'])
    assert plan['build_commands']==COMMANDS
    assert plan['built_clients']==CLIENTS and plan['parent_image_sha256']==IMAGES
    assert plan['previous_registry_event']['event']=='window_release'and plan['previous_registry_event']['future_grant']is False
'''
  fixed={k:p[k]for k in ('schema','label','GPU_masked','model_inference','model_payload_access','lease_policy','leases','ports','cpu_limit_mc','remote_installation','normal_artifact_promoted','future_grant','build_seconds','review_seconds','whole_seconds','performance_assessed','boot_id','registry_path','min_memory_available_kib','runtime_min_memory_available_kib','min_disk_free_bytes')}
  validate=validate.replace('FIXED',repr(fixed)).replace('INSTALLED_PINS',repr({k:v['sha256']for k,v in installed.items()})).replace('COMMANDS',repr(recipes)).replace('CLIENTS',repr(p['built_clients'])).replace('IMAGES',repr(p['parent_image_sha256']))
  edits.append((node.lineno,node.end_lineno,validate))
lines=source.splitlines(True)
for a,b,text in sorted(edits,reverse=True):lines[a-1:b]=[text]
source=''.join(lines).replace('GPU_masked=False','GPU_masked=True').replace('model_inference=True','model_inference=False').replace("gpu_masked=role == 'review'",'gpu_masked=True')
# Bind variable-size contract data by canonical digest rather than embedding
# a second complete copy in the SSH controller argument. Shared helper bytes
# and the fixed scope/command/image constraints remain independently bound.
class CompactContract(ast.NodeTransformer):
 def visit_Compare(self,node):
  self.generic_visit(node)
  if len(node.ops)==1 and isinstance(node.ops[0],ast.Eq)and isinstance(node.comparators[0],(ast.Dict,ast.List)):
   try:value=ast.literal_eval(node.comparators[0])
   except (ValueError,TypeError):return node
   want=hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
   left=ast.unparse(node.left)
   return ast.parse("hashlib.sha256(json.dumps("+left+",sort_keys=True,separators=(',',':')).encode()).hexdigest()=="+repr(want),mode='eval').body
  return node
t=ast.parse(source)
t.body=[n for n in t.body if not(isinstance(n,ast.Assign)and isinstance(n.targets[0],ast.Name)and n.targets[0].id=='INSTALLED')]
for node in t.body:
 if isinstance(node,ast.FunctionDef)and node.name=='validate':
  CompactContract().visit(node)
  node.body.append(ast.parse("assert len(plan['installed_files'])=="+str(len(installed))).body[0])
source='# SPDX-License-Identifier: MIT\n'+ast.unparse(ast.fix_missing_locations(t))+'\n'
(H/'window-runner.py').write_text(source)
launcher=(H/'launch-window.py').read_text()
launcher=launcher.replace('    output = HERE /',"    if len(command[-1].encode()) >= 96 * 1024:\n        raise ValueError('Frozen SSH controller exceeds the local argument bound')\n    output = HERE /")
(H/'launch-window.py').write_text(launcher)

p['local_inputs']={n:str((H/n).relative_to(R))for n in staged}
p['staged_sha256']={n:sha(H/n)for n in staged};p['staged_sizes']={n:(H/n).stat().st_size for n in staged}
p['test_fixture_only_not_admission']=True
(H/'validation-fixture.json').write_text(json.dumps(p,indent=2)+'\n')
s=(A/'freeze-plan.py').read_text().replace('r901-original-f32-cost2k/lie-original-f32-cost2k-20261109-r901','r902-original-f32-cost2k-retry/lie-original-f32-cost2k-20261109-r902').replace("cases=len(p['case_specs'])","commands=len(p['build_commands'])")
(H/'freeze-plan.py').write_text(s)
print(json.dumps(dict(prepared=True,compile_units=2,client_links=2,installed_files=len(installed),new_GPU_run=False)))
