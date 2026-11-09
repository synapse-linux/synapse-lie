# SPDX-License-Identifier: MIT
"""Only two matched saved loaders differ; canonical timing/frontend stays fixed."""
import ast,hashlib,json,shutil,struct
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
A=H.parent/'r900-original-f32-model-diagnostic';B=H.parent/'r897-original-f32-matched-build-kit'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=read(A/'window-plan.json');assert read(A/'verification.json')['passed']
P=H.parent/'r901-original-f32-cost2k';assert read(P/'verification.json')['external_passed']
assert read(P/'actual-numerical-driver-result.json')['actual_child_exit_code']==1
b=B/read(B/'masked-build-plan.json')['label'];build=read(b/'workspace/build/build-result.json')
assert build['exactly_one_host_archive_member_changed_per_arm']and build['all_39_model_numerical_images_exact']
label='lie-original-f32-cost2k-20261109-r902';remote=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/label
clients={}
for arm in('parent','original-f32'):
 x=build['arms'][arm]['clients']['captured'];path=b/'workspace'/x['path'];assert sha(path)==x['sha256']
 clients[arm]=dict(path=str(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/b.name/'workspace'/x['path']),sha256=x['sha256'],bytes=path.stat().st_size)
for n in ['owned-helpers.py','launch-window.py','drive-window.py','collect.py','external-check.py','safe-extraction.py','amdgpu_function_isa.py','hip_codeobjects.py','indexer-word-model-trace.py','q8-weight-hint-model-trace.py','q8-weight-hint-normal-images.py','q8-weight-hint-normal-model-gates.py','storage-inspect.py','tokens.json','expected-small.hsaco']:
 data=(A/n).read_bytes()
 if n=='external-check.py':data=data.replace(old['label'].encode(),label.encode())
 (H/n).write_bytes(data)
shutil.copyfile(R/'tools/qualification/qwen_f32_cost_review.py',H/'review.py')
shutil.copyfile(R/'tools/qualification/qwen_f32_model_review.py',H/'model-diagnostic-review.py')
shutil.copyfile(R/'tools/qualification/model_walk_rates.py',H/'model_walk_rates.py')
cases=[]
for mode in('ar','mtp'):
 for name in ('control-warmup','candidate-warmup','control-a','candidate-a','candidate-b','control-b'):
  cases.append(dict(mode=mode,rate_case=name,name=mode+'-'+name,arm='original-f32'if name.startswith('candidate')else'parent',warmup=name.endswith('warmup'),measured=not name.endswith('warmup')))
staged={'core-case.py','review.py','model-diagnostic-review.py','model_walk_rates.py','window-runner.py','owned-helpers.py','amdgpu_function_isa.py','hip_codeobjects.py','indexer-word-model-trace.py','q8-weight-hint-model-trace.py','q8-weight-hint-normal-images.py','q8-weight-hint-normal-model-gates.py','storage-inspect.py','tokens.json','expected-small.hsaco'}
installed={x['path']:dict(x)for x in old['installed_files']}
for client in clients.values():installed[client['path']]=dict(client)
source=(A/'window-runner.py').read_text().replace(old['label'],label).replace('lie.original-f32-model-diagnostic.v1','lie.original-f32-cost.v1')
source=source.replace('build_seconds=1800, review_seconds=600, whole_seconds=3000','build_seconds=3300, review_seconds=600, whole_seconds=4200')
source=source.replace("assert plan['performance_assessed'] is False","assert plan['performance_assessed'] is True")
lines=source.splitlines(True)
for node in ast.parse(source).body:
 if isinstance(node,ast.Assign)and node.targets[0].id in ('STAGED','INSTALLED'):
  key=node.targets[0].id;lines[node.lineno-1:node.end_lineno]=[key+' = '+repr(staged if key=='STAGED'else list(installed))+'\n']
source=''.join(lines);start=source.index("    assert plan['model_client']==");end=source.index("    assert plan['previous_registry_event']['future_grant']",start)
source=source[:start]+'''    assert plan['model_clients']=='''+repr(clients)+'''
    assert plan['per_model_seconds']==240
    assert plan['case_specs']=='''+repr(cases)+'''
    assert plan['new_host_compile_or_link'] is False
    assert plan['profiler_used'] is False
'''+source[end:]
(H/'window-runner.py').write_text(source)
p=dict(old)
for n in ['model_client','model_client_sha256']:p.pop(n,None)
p.update(schema='lie.original-f32-cost.v1',label=label,model_clients=clients,case_specs=cases,performance_assessed=True,
 profiler_used=False,normal_default_changed=False,build_seconds=3300,review_seconds=600,whole_seconds=4200,per_model_seconds=240,
 previous_registry_event=read(P/'external-check.json')['registry_tail'],previous_registry_sha256=None,
 case_argv={},expected_identity={mode:dict(old['expected_identity'][mode],ctx_start=2048,ctx_max=2048,output_limit=128)for mode in('ar','mtp')},
 input_prefix_sha256=hashlib.sha256(b''.join(struct.pack('<I',x)for x in read(H/'tokens.json')[:2048])).hexdigest(),
 matched_actual_build_sha256=sha(b/'workspace/build/build-result.json'),matched_actual_review_sha256=sha(b/'independent-review.json'),
 only_host_loader_changed=True,all_39_numerical_images_match=True,
 authorization_basis='Standing original-model .157 benchmark authorization; one matched original-F32 preparation cost comparison, unprofiled fixed physical PP2048/TG128 C1/core corpus walk with paired process warmups and ABBA separately AR/MTP. Same source/reference frontend/cache/allocation policy. Quality and default adoption remain separate. No build, install, tuning, cleanup or future grant; fresh live failed-but-retired R901 retirement/KFD/model/thermal/resource gates with waived FD/ports.')
for index,spec in enumerate(cases):
 mode=spec['mode'];name=spec['name'];stem=f'{index:02d}-'+name
 argv=list(old['case_argv'][mode][8:]);argv[0]=clients[spec['arm']]['path']
 for flag,value in {'--output':str(remote/(stem+'.jsonl')),'--tokens-file':str(remote/'tokens.json'),'--ctx-start':'2048','--ctx-max':'2048','--gen-tokens':'128'}.items():argv[argv.index(flag)+1]=value
 p['case_argv'][name]=argv
p['installed_files']=list(installed.values())
p['local_inputs']={n:str((H/n).relative_to(R))for n in staged}
p['staged_sha256']={n:sha(H/n)for n in staged};p['staged_sizes']={n:(H/n).stat().st_size for n in staged}
p['test_fixture_only_not_admission']=True
(H/'validation-fixture.json').write_text(json.dumps(p,indent=2)+'\n')
s=(A/'freeze-plan.py').read_text().replace("prior=H.parent/'r899-original-f32-numerical-retry/lie-original-f32-numerical-20261109-r899'", "prior=H.parent/'r901-original-f32-cost2k/lie-original-f32-cost2k-20261109-r901'")
s=s.replace('cases=48',"cases=len(p['case_specs'])")
(H/'freeze-plan.py').write_text(s)
print(json.dumps(dict(prepared=True,fresh_processes=12,measured=8,process_warmups=4,physical_prompt=2048,output_tokens=128,profiler=False,remote_stage=False,GPU_used=False)))
