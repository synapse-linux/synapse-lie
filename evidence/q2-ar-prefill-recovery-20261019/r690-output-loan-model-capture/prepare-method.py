# SPDX-License-Identifier: MIT
"""Two opaque-loan model diagnostics over the exact R685 OFF/ON composition."""
import ast,copy,hashlib,json,os,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r670-current-iq2-route-capture';P=E/'r688-output-origin-component'
LABEL='lie-output-loan-capture-20261031-r690'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(text,name):
 n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name==name)
 return ''.join(text.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(text,name,new):
 old=function(text,name);assert text.count(old)==1;return text.replace(old,new.rstrip()+'\n',1)
assert all(os.environ.get(k)=='-1'for k in['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
assert not(H/'method-draft.json').exists()
b=read(E/'r689-output-loan-preparation/matched-build-receipt.json');a=read(E/'r682-output-fixed-preparation/ISA-audit.json')
assert b['passed']and b['all38_GPU_images_preserved']and not b['GPU_used']
assert sha(R/b['binary']['path'])==b['binary']['sha256']
for name in['launch-window.py','drive-window.py','replay.py','storage-inspect.py']:(H/name).write_bytes((OLD/name).read_bytes())
(H/'build-result.json').write_bytes((E/'r689-output-loan-preparation/matched-build-receipt.json').read_bytes())
case=(OLD/'core-case.py').read_text().replace('assert index==0','assert type(index)is int and index in[0,1]').replace("stem='0-route-capture'",'''stem=str(index)+'-'+p['cases'][index]''')
case=case.replace(" return argv,env"," env['LIE_DIAG_OUTPUT_COMPLETE_TILE']=str(index)\n return argv,env")
case=case.replace('proof=m.check_case(r,p)','proof=m.check_case(r,p,index)')
(H/'core-case.py').write_text(case)
review=(OLD/'review.py').read_text().replace("Path(__file__).with_name('route-review.py')","Path(__file__).with_name('loan-review.py')")
single=function(review,'check_case').replace('def check_case(r,p):','def check_case(r,p,index):').replace("stem='0-route-capture'",'''stem=str(index)+'-'+p['cases'][index]''')
single=single.replace(" assert v['env_delta']==environment"," environment['LIE_DIAG_OUTPUT_COMPLETE_TILE']=str(index)\n assert v['env_delta']==environment")
single=single.replace("route=Q.review_log(log,48,replay=r/'fixture-route-replay')","loans=Q.review_log(log,p['expected_loan_events'])")
single=single.replace(" expected=(r/'expected-parent.hsaco').read_bytes();assert expected==(r/'expected-candidate.hsaco').read_bytes()\n",'')
single=single.replace(" for role in ['parent','candidate']:\n  storage=", " for role in ['parent','candidate']:\n  expected=(r/('expected-'+role+'.hsaco')).read_bytes()\n  assert sha(r/('expected-'+role+'.hsaco'))==p['loaded_images'][role]['sha256']\n  storage=")
single=single.replace("return dict(case='route-capture',passed=True,performance_assessed=False,quality_assessed=False,original_model=True,route_events=route,actual_host_route_capture_verified=True,physical_prefix_and_native_first_output_checked=True,actual_complete_loaded_images_verified=True,direct_original_storage_unchanged=True)","return dict(case=p['cases'][index],candidate=bool(index),passed=True,performance_assessed=False,quality_assessed=False,original_model=True,loan_metadata=loans,actual_C17_loan_capture_verified=True,physical_prefix_and_native_first_output_checked=True,actual_complete_loaded_images_verified=True,direct_original_storage_unchanged=True)")
assert 'route=Q.review_log'not in single
review=replace(review,'check_case',single)
review=replace(review,'check', '''def check(r,want):
 assert sha(r/'plan.json')==want;p=json.loads((r/'plan.json').read_text())
 assert p['schema']=='synapse-lie.output-loan-model-capture.v1'and p['cases']==['loan-control','loan-candidate']and p['performance_assessed']is False
 for name,digest in p['staged_sha256'].items():assert sha(r/name)==digest,name
 b=json.loads((r/'binding.json').read_text())
 assert b['passed']and b['identical_complete_GPU_fatbin']and b['no_GPU_readback_event_sync_or_new_allocation']and b['provider_archives_byte_identical']and b['all38_GPU_images_preserved']
 assert b['binary']['sha256']==p['staged_sha256']['fixture-bench']and b['hip_fatbin']['sha256']==p['hip_fatbin_sha256']
 return dict(passed=True,runs=[check_case(r,p,i)for i in range(2)],actual_original_model_frontiers=2,metadata_events=72,independent_C17_formatter_and_Python_reader=True,normal_default_changed=False,performance_assessed=False,quality_assessed=False,MTP_optimization_paused=True)''')
(H/'review.py').write_text(review)
p=copy.deepcopy(read(OLD/'window-plan.json'));prior=read(P/'window-plan.json')
for key in['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope','expected_route_events']:p.pop(key,None)
local={'fixture-bench':b['binary']['path'],'binding.json':str((H/'build-result.json').relative_to(R)),
 'expected-parent.hsaco':a['normal_module']['path'],'expected-candidate.hsaco':a['image']['path'],
 'tokens.json':read(OLD/'window-plan.json')['local_inputs']['tokens.json'],
 'loan-review.py':'tools/qualification/review-output-loan-capture.py'}
for name in['core-case.py','review.py','storage-inspect.py']:local[name]=str((H/name).relative_to(R))
for path,digest in b['source_sha256'].items():assert sha(R/path)==digest,path
for path,digest in b['original_link_inputs_sha256'].items():assert sha(Path(path))==digest,path
preflight=subprocess.run([str(R/b['binary']['path']),'--build-info'],capture_output=True,check=True,timeout=20)
(H/'masked-build-info.json').write_bytes(preflight.stdout)
p.update(schema='synapse-lie.output-loan-model-capture.v1',label=LABEL,method_only_draft=True,
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
 cases=['loan-control','loan-candidate'],case_seconds={'loan-control':900,'loan-candidate':900},per_command_seconds=900,whole_seconds=2400,
 local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
 fixture_names=['fixture-bench'],preflight_identities={'fixture-bench':json.loads(preflight.stdout)},
 loaded_images={role:dict(sha256=sha(R/local['expected-'+role+'.hsaco']),bytes=(R/local['expected-'+role+'.hsaco']).stat().st_size)for role in['parent','candidate']},
 expected_loan_events=36,model_inference=True,hip_fatbin_sha256=b['hip_fatbin']['sha256'],
 build_receipt_sha256=sha(H/'build-result.json'),prior_CPU_static_preparation_sha256=sha(H/'build-result.json'),
 source_sha256=dict(b['source_sha256'],**{str(f.relative_to(R)):sha(f)for f in[R/'tools/qualification/review-output-loan-capture.py',R/'tools/qualification/test-output-loan-review.py']}),
 hypothesis='Record all36actual opaque W/X/Y/stream loans in each R685-native/full-tile model arm. One original-Q2 physical2048 C1/chunk2048/TG1/cache0 request per arm. No alignment outcome is presupposed; logging invalidates throughput. Same38 GPU images, archive inputs, values, algorithm and allocation policy;no numerical or executor rebuild, GPU readback/event/sync, new allocation or quality claim.')
s=(OLD/'window-runner.py').read_text();f=function(s,'stage_bundle');i=f.index('    if set(expected) != ');j=f.index(':\n',i);s=replace(s,'stage_bundle',f[:i]+'    if set(expected) != '+repr(set(local))+f[j:])
f=function(s,'validate_scope');i=f.index('    expected=');j=f.index('\n',i)
excluded={'source_commit','method_only_draft','predecessor_pending','predecessor_pending_plan_sha256','analysis_source_sha256','runner_source_sha256','launcher_sha256','local_driver_sha256','external_checker_sha256'}
s=replace(s,'validate_scope',f[:i]+'    expected='+repr({k:v for k,v in p.items()if k not in excluded})+f[j:])
s=replace(s,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
(H/'window-runner.py').write_text(s)
(H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace('lie-current-iq2-route-capture-20261031-r670',LABEL))
test=(OLD/'test-method.py').read_text().replace("OLD=H.parent/'r668-q8-paired-transport-component'","OLD=H.parent/'r670-current-iq2-route-capture'").replace('0-route-capture-exit.json','0-loan-control-exit.json')
test=test.replace("changed=={'stage_bundle','validate_scope','validate_preflight'}","changed=={'stage_bundle','validate_scope'}")
(H/'test-method.py').write_text(test)
freeze=(OLD/'freeze-plan.py').read_text().replace("P = H.parent / 'r668-q8-paired-transport-component'","P = H.parent / 'r688-output-origin-component'")
freeze=freeze.replace(" and replay['artifact_hashes_reverified_after_replay']",'')
freeze=freeze.replace("and replay['artifact_hashes_reverified_after_replay']",'')
freeze=freeze.replace("==29","==93")
(H/'freeze-plan.py').write_text(freeze);(H/'test-freeze.py').write_bytes((OLD/'test-freeze.py').read_bytes())
for key,name in[('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,cases=p['cases'],metadata_events=72,staged_files=len(local))))
