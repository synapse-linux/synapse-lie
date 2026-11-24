# SPDX-License-Identifier: MIT
"""Close the only open candidate; no additional tuning or algorithm variants."""
import ast,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
A=E/'r902-original-f32-cost2k-retry';B=E/'r900-original-f32-model-diagnostic';C=E/'r906-original-f32-final-qualification';D=E/'r905-original-f32-tiled-build-transport2';N=E/'r899-original-f32-numerical-retry'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=read(A/'window-plan.json');build=read(D/'delivery.json');assert build['passed']and build['external_retirement_passed']
label='lie-original-f32-final-continuation-20261109-r907';remote=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/label
for name in ('owned-helpers.py','launch-window.py','drive-window.py','collect.py','external-check.py','safe-extraction.py'):
 source=(E/'r905-original-f32-tiled-build-retry'/name).read_bytes()
 if name=='external-check.py':source=source.replace(b'lie-original-f32-tiled-build-20261109-r905',label.encode())
 if name in ('launch-window.py','collect.py'):source=source.replace(b'"GPU_masked": True, "model_inference": False',b'"GPU_masked": False, "model_inference": True').replace(b'GPU_masked=True, model_inference=False',b'GPU_masked=False, model_inference=True')
 (H/name).write_bytes(source)
clients={'parent':dict(old['model_clients']['original-f32']),'original-f32':dict(build['clients']['captured'])}
numeric=dict(build['clients']['numerical']);cases=old['case_specs']
p={key:old[key]for key in ('boot_id','registry_path','model_assets','normal_cache','lease_policy','leases','ports','cpu_limit_mc','min_memory_available_kib','runtime_min_memory_available_kib','min_disk_free_bytes','fixed_environment','expected_identity','expected_small_image_sha256','input_prefix_sha256','profiler_path')}
p.update(schema='lie.original-f32-final-qualification.v1',label=label,GPU_masked=False,model_inference=True,model_payload_access=True,remote_installation=False,
 normal_artifact_promoted=False,normal_default_changed=False,future_grant=False,build_seconds=3000,review_seconds=600,whole_seconds=4200,per_model_seconds=240,
 performance_assessed=True,new_host_compile_or_link=False,new_numerical_GPU_compile=False,model_clients=clients,numerical_client=numeric,case_specs=cases,case_argv={},
 previous_registry_event=read(C/'external-check.json')['registry_tail'],previous_registry_sha256=None,
 reused_inputs=read(N/'window-plan.json')['reused_inputs'],profile_identity=read(B/'window-plan.json')['expected_identity'],profile_input_sha256=read(B/'window-plan.json')['input_prefix_sha256'],profile_argv={},
 expected_candidate_image_sha256=build['new_module_sha256'],
 authorization_basis='Owner: close optimizations and verify correctness with original Terminal Bench Mini. One finite final F32 candidate qualification first: CPU replay of exact saved R906 original-F32 arrays against unchanged FP64 oracle, correcting only the reader LDS allocation from declared8448 to hardware-rounded8704; no repeated numerical GPU command; then two original-model AR/MTP 8K/TG4 launch/HSA diagnostics; then the final matched unprofiled physical PP2048/TG128 C1/core ABBA comparison separately AR/MTP. All runs stop on first gate failure. No new variant, build, install, tuning, cleanup, harness patch, precision narrowing or future grant. Fresh R906 retirement/registry/KFD/model/resource/thermal gates with owner-waived FD/ports.')
for index,spec in enumerate(cases):
 argv=list(old['case_argv'][spec['name']]);argv[0]=clients[spec['arm']]['path']
 for flag,value in {'--tokens-file':str(remote/'tokens.json'),'--output':str(remote/(f'{index:02d}-'+spec['name']+'.jsonl'))}.items():argv[argv.index(flag)+1]=value
 p['case_argv'][spec['name']]=argv
for mode,argv in read(B/'window-plan.json')['case_argv'].items():
 argv=list(argv);argv[8]=clients['original-f32']['path']
 for flag,value in {'--output-directory':str(remote/('profile-'+mode+'-trace')),'--tokens-file':str(remote/'tokens.json'),'--output':str(remote/('profile-'+mode+'.jsonl'))}.items():argv[argv.index(flag)+1]=value
 p['profile_argv'][mode]=argv
prior=C/'lie-original-f32-final-qualification-20261109-r906'
closed=read(prior/'strong-closure.json');verified=read(C/'verification.json')
assert verified['external_passed']and not verified['passed']and closed['passed']is False
saved={name:pin for name,pin in closed['artifact_hashes'].items()if name.startswith(('inputs/','array-'))or name=='numerical-result.json'}
assert saved and all(sha(prior/name)==pin for name,pin in saved.items())
p['saved_numerical']=dict(root=str(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/prior.name),artifact_hashes=saved,
 strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],original_failed_reader_preserved=True)
installed={x['path']:dict(x)for x in old['installed_files']}
for name,pin in saved.items():
 path=str(Path(p['saved_numerical']['root'])/name);installed[path]=dict(path=path,sha256=pin,bytes=(prior/name).stat().st_size)
for x in [*clients.values(),numeric,*p['reused_inputs'].values()]:installed[x['path']]=dict(x)
p['installed_files']=list(installed.values())
staged={'core-case.py','review.py','window-runner.py','owned-helpers.py','array-review.py','cost-review.py','image-review.py','q8-weight-hint-normal-model-gates.py','storage-inspect.py','model_walk_rates.py','tokens.json','expected-control.hsaco','expected-candidate.hsaco'}
source=(E/'r905-original-f32-tiled-build-retry/window-runner.py').read_text();tree=ast.parse(source)
fixed={k:p[k]for k in ('schema','label','GPU_masked','model_inference','model_payload_access','lease_policy','leases','ports','cpu_limit_mc','remote_installation','normal_artifact_promoted','future_grant','build_seconds','review_seconds','whole_seconds','performance_assessed','boot_id','registry_path','min_memory_available_kib','runtime_min_memory_available_kib','min_disk_free_bytes','new_host_compile_or_link','new_numerical_GPU_compile')}
bound_keys=['saved_numerical','model_clients','numerical_client','case_specs','case_argv','reused_inputs','profile_identity','profile_input_sha256','profile_argv','expected_candidate_image_sha256','expected_small_image_sha256','fixed_environment','expected_identity','input_prefix_sha256','profiler_path']
contract={key:p[key]for key in bound_keys};contract['installed_pins']={x['path']:x['sha256']for x in p['installed_files']}
want=hashlib.sha256(json.dumps(contract,sort_keys=True,separators=(',',':')).encode()).hexdigest()
validate='''def validate(plan):
 fixed=FIXED
 for key,value in fixed.items():assert type(plan.get(key))is type(value)and plan[key]==value,key
 for key in ('local_inputs','staged_sha256','staged_sizes'):assert set(plan[key])==STAGED,key
 for name in STAGED:
  pin=plan['staged_sha256'][name]
  assert isinstance(pin,str)and len(pin)==64 and all(c in '0123456789abcdef'for c in pin)
  assert type(plan['staged_sizes'][name])is int and 0<plan['staged_sizes'][name]<8*1024**2
 assert plan['staged_sha256']['owned-helpers.py']==hashlib.sha256(HELPER_SOURCE.encode()).hexdigest()
 value={key:plan[key]for key in BOUND_KEYS};value['installed_pins']={x['path']:x['sha256']for x in plan['installed_files']}
 assert hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()==WANT
 assert len(plan['installed_files'])==COUNT
 assert all(type(x['bytes'])is int and 0<x['bytes']<1024**3 for x in plan['installed_files'])
 assert plan['previous_registry_event']['event']=='window_release'and plan['previous_registry_event']['future_grant']is False
'''.replace('FIXED',repr(fixed)).replace('BOUND_KEYS',repr(bound_keys)).replace('WANT',repr(want)).replace('COUNT',str(len(installed)))
for index,node in enumerate(tree.body):
 if isinstance(node,ast.Assign)and isinstance(node.targets[0],ast.Name)and node.targets[0].id in ('LABEL','STAGED'):
  node.value=ast.parse(repr(label if node.targets[0].id=='LABEL'else staged),mode='eval').body
 if isinstance(node,ast.FunctionDef)and node.name=='validate':tree.body[index]=ast.parse(validate).body[0]
source='# SPDX-License-Identifier: MIT\n'+ast.unparse(ast.fix_missing_locations(tree))+'\n'
source=source.replace('GPU_masked=True','GPU_masked=False').replace('model_inference=False','model_inference=True').replace('gpu_masked=True',"gpu_masked=role == 'review'")
(H/'window-runner.py').write_text(source)
p['local_inputs']={n:str((H/n).relative_to(R))for n in staged};p['staged_sha256']={n:sha(H/n)for n in staged};p['staged_sizes']={n:(H/n).stat().st_size for n in staged};p['test_fixture_only_not_admission']=True
(H/'validation-fixture.json').write_text(json.dumps(p,indent=2)+'\n')
s=(E/'r905-original-f32-tiled-build-retry/freeze-plan.py').read_text().replace('r902-original-f32-cost2k-retry/lie-original-f32-cost2k-20261109-r902','r906-original-f32-final-qualification/lie-original-f32-final-qualification-20261109-r906').replace("commands=len(p['build_commands'])","model_processes=14")
(H/'freeze-plan.py').write_text(s)
print(json.dumps(dict(prepared=True,numerical_cases_reused=2,profiled_model_processes=2,unprofiled_model_processes=12,new_GPU_work=False)))
