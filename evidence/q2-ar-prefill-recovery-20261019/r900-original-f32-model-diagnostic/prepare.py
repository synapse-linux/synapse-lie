# SPDX-License-Identifier: MIT
"""Connect exact saved model client to unchanged native core event methods."""
import ast,hashlib,json,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
A=H.parent/'r898-original-f32-numerical';P=H.parent/'r887-q8-normal-delivery-model-gates'
B=H.parent/'r897-original-f32-matched-build-kit';V=H.parent/'r899-original-f32-numerical-retry'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
old=read(A/'window-plan.json');prior=read(V/'window-plan.json');normal=read(P/'window-plan.json')
assert read(V/'verification.json')['passed']and read(V/'external-check.json')['passed']
label='lie-original-f32-model-diagnostic-20261109-r900';remote=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/label
built=B/read(B/'masked-build-plan.json')['label'];build=read(built/'workspace/build/build-result.json')
arm=build['arms']['original-f32'];client=arm['clients']['captured']
model_client=str(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/built.name/'workspace'/client['path'])
assert sha(built/'workspace'/client['path'])==client['sha256']
for n,path in normal['local_inputs'].items():
 if n.endswith('.py')and n not in ('core-case.py','review.py'):
  assert sha(R/path)==normal['staged_sha256'][n]
  shutil.copyfile(R/path,H/n)
shutil.copyfile(R/'tools/qualification/qwen_f32_model_review.py',H/'review.py')
shutil.copyfile(R/normal['local_inputs']['tokens.json'],H/'tokens.json')
small=built/'workspace/build/numerical-client/images/co00.hsaco'
assert sha(small)=='1acb5529dff7e68dd40462a25fbc4dbf32b2fb8a3530892752f165f6c879768c'
shutil.copyfile(small,H/'expected-small.hsaco')
staged={p.name for p in H.glob('*.py')if p.name not in ('prepare.py','qualify.py','freeze-plan.py','launch-window.py','drive-window.py','collect.py','external-check.py','safe-extraction.py')}
staged|={'window-runner.py','tokens.json','expected-small.hsaco'}
installed=[dict(x)for x in old['installed_files']if x['path']!=old['numerical_client']]
installed.append(dict(path=model_client,bytes=(built/'workspace'/client['path']).stat().st_size,sha256=client['sha256']))
source=(A/'window-runner.py').read_text().replace(old['label'],label)
source=source.replace('lie.original-f32-numerical.v1','lie.original-f32-model-diagnostic.v1')
source=source.replace('model_inference=False','model_inference=True')
source=source.replace('build_seconds=1200, review_seconds=600, whole_seconds=2400','build_seconds=1800, review_seconds=600, whole_seconds=3000')
lines=source.splitlines(True)
for node in ast.parse(source).body:
 if isinstance(node,ast.Assign)and node.targets[0].id in ('STAGED','INSTALLED'):
  name=node.targets[0].id;lines[node.lineno-1:node.end_lineno]=[name+' = '+repr(staged if name=='STAGED'else[x['path']for x in installed])+'\n']
source=''.join(lines)
a=source.index("    assert plan['numerical_client']")
b=source.index("    assert plan['previous_registry_event']['future_grant']",a)
source=source[:a]+'''    assert plan['model_client']=='''+repr(model_client)+'''
    assert plan['model_client_sha256']=='''+repr(client['sha256'])+'''
    assert plan['per_model_seconds']==720
    assert plan['case_specs']==[dict(mode='ar',name='profile-f32-ar-8192'),dict(mode='mtp',name='profile-f32-mtp-8192')]
    assert plan['new_host_compile_or_link'] is False
'''+source[b:]
(H/'window-runner.py').write_text(source)
(H/'external-check.py').write_text((A/'external-check.py').read_text().replace(old['label'],label))
plan=dict(old)
for n in ['original_inputs','numerical_client','numerical_client_sha256','profiled_case_indices','per_case_seconds','original_precision_plan_sha256','original_precision_audit_sha256']:
 plan.pop(n,None)
plan.update(schema='lie.original-f32-model-diagnostic.v1',label=label,model_inference=True,
 model_client=model_client,model_client_sha256=client['sha256'],new_host_compile_or_link=False,new_numerical_GPU_compile=False,
 build_seconds=1800,review_seconds=600,whole_seconds=3000,per_model_seconds=720,
 previous_registry_event=read(V/'external-check.json')['registry_tail'],previous_registry_sha256=None,
 expected_small_image_sha256=sha(small),case_specs=[dict(mode='ar',name='profile-f32-ar-8192'),dict(mode='mtp',name='profile-f32-mtp-8192')],
 input_prefix_sha256=normal['input_prefix_sha256']['8192'],
 expected_identity={mode:normal['expected_identity']['profile-normal-'+mode+'-8192']for mode in ('ar','mtp')},
 fixed_environment=dict(normal['fixed_environment'],LIE_DIAG_SSM_Q8_BUFFER='0',LIE_DIAG_SSM_LDS_COLOUR='0',LIE_QWEN_GDN_WINDOW8='0',LIE_BENCH_FORCE_SNAPSHOT='1',LIE_QWEN_PREFILL_SSM_SCHEDULE='0',LIE_QWEN_PREFILL_SSM_TILE128='0',LIE_DIAG_IQ2_NARROW_COMMIT='0'),
 case_argv={},model_path=normal['model_path'],normal_cache=normal['normal_cache'],
 authorization_basis='Standing owner-authorized original-weight .157 tests; saved R897 original-F32 captured client, one masked preflight per AR/MTP, two profiled original core diagnostics only. No build/kernel changes, task harness, quality/speed claim or future grant; fresh live retirement/KFD/model/thermal guards with owner-waived leases and ports.')
for i,mode in enumerate(('ar','mtp')):
 stem=str(i)+'-'+mode
 command=[model_client,'--model',plan['model_path'],'--output',str(remote/(stem+'.jsonl')),'--rope-scaling','yarn2','--prefill-chunk','2048','--users','1','--warmups','0','--ignore-eos','--kv-live-session-cache','off','--suite','corpus-walk-core','--tokens-file',str(remote/'tokens.json'),'--ctx-alloc','262273','--ctx-start','8192','--ctx-max','8192','--step-incr','2048','--gen-tokens','4','--repetitions','1','--kv-cache-ram-mb','0','--restore','auto']
 if mode=='mtp':command.append('--mtp')
 plan['case_argv'][mode]=[plan['profiler_path'],'--kernel-trace','--hip-trace','--output-format','csv','--output-directory',str(remote/(stem+'-profile')),'--',*command]
plan['installed_files']=installed
plan['local_inputs']={n:str((H/n).relative_to(R))for n in staged}
plan['staged_sha256']={n:sha(H/n)for n in staged}
plan['staged_sizes']={n:(H/n).stat().st_size for n in staged}
plan['test_fixture_only_not_admission']=True
for name in ('launch-window.py','collect.py'):
 text=(H/name).read_text().replace('model_inference=False','model_inference=True').replace('"model_inference": False','"model_inference": True')
 (H/name).write_text(text)
(H/'validation-fixture.json').write_text(json.dumps(plan,indent=2)+'\n')
print(json.dumps(dict(prepared=True,original_model_cases=2,new_build=False,new_kernel=False,remote_stage=False,GPU_used=False)))
