# SPDX-License-Identifier: MIT
"""Bind the actual R886 normal build and prepare, never admit, two model gates."""
import ast,copy,hashlib,json,re,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r869-q8-weight-hint-symmetric-model-route';BUILD=E/'r886-q8-weight-hint-normal-build-retry'
LABEL='lie-q8-normal-delivery-model-gates-20261108-r887'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not(H/'method-draft.json').exists()
bp=read(BUILD/'masked-build-plan.json');v=read(BUILD/'verification.json');external=read(BUILD/'external-check.json')
B=BUILD/bp['label'];W=B/'workspace';s=read(B/'strong-closure.json');release=read(B/'release.json');proof=read(W/'build/build-receipt.json')
assert v['passed']and v['external_passed']and external['passed']and s['passed']and release['passed']and proof['passed']
assert sha(B/'plan.json')==sha(BUILD/'masked-build-plan.json')==s['plan_sha256']==release['plan_sha256']
assert sha(B/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(B/'release.json')==v['release_sha256']==external['release_sha256']
assert len(s['artifact_hashes'])==v['artifact_hashes_verified']==7662
for n,pin in s['artifact_hashes'].items():assert sha(B/n)==pin,n
assert proof['actual_CTests']==38 and proof['numerical_HIP_units_compiled']==1
assert proof['all38_original_images_exact']and proof['three_MTP_views_preserved']and proof['HTTP_fix_preserved']
assert proof['actual_normal_model_GPU_test']is False and proof['normal_artifact_promoted']is False
for n in ['launch-window.py','drive-window.py','collect.py','safe-extraction.py','observe-live.py']:(H/n).write_bytes((OLD/n).read_bytes())
prior=read(OLD/'window-plan.json');p=copy.deepcopy(prior)
for k in ['runner_source_sha256','launcher_sha256','local_driver_sha256','external_checker_sha256',
 'method_checks_sha256','analysis_source_sha256','symmetric_host_binding_sha256','predecessor','previous_registry_event','previous_registry_sha256']:p.pop(k,None)
p.update(schema='synapse-lie.q8-weight-hint-normal-model-gates.v1',label=LABEL,
 same_binary=True,normal_selected=True,normal_default_changed=False,method_only_draft=True,predecessor_pending=BUILD.name,
 authorization='Standing direct user .157 optimization authorization,CPU100C and owner-waived FDs/ports. Exactly two original-Q2 C1 8K/TG4 diagnostic profiles with the actual R886 normal captured client: ordinary AR then embedded MTP, no private Q8 override. Fresh live gates before stage;collection/hash/independent review/strong owned closure/release/external check. No build,install,tuning,heavy model hash,conversion,foreign cleanup,promotion,reservation or future grant.',
 hypothesis='Verify public normal hint selection in ordinary AR and its exclusion in actual MTP, including loaded modules and host/GPU replay distinctions.',
 build_proof_sha256=sha(W/'build/build-receipt.json'),actual_build_qualification_sha256=sha(BUILD/'qualification.json'),
 numerical_contract='Exact qualified Q8 hint function and original38 images; no runtime/numerical source changes from R886.',
 MTP_optimization_paused=True,whole_seconds=2400,per_command_seconds=900,review_seconds=600,
 cases=['profile-normal-ar-8192','profile-normal-mtp-8192'],
 case_specs=[dict(name='profile-normal-ar-8192',mtp=False,start=8192,maximum=8192,tg=4,profiled=True,performance_assessed=False,loaded_roles={'parent':'cu','candidate':'hint'}),
 dict(name='profile-normal-mtp-8192',mtp=True,start=8192,maximum=8192,tg=4,profiled=True,performance_assessed=False,loaded_roles={'parent':'cu','candidate':'cu'})])
p['case_seconds']={n:900 for n in p['cases']}
captured=W/proof['binaries']['captured']['path'];assert sha(captured)==proof['binaries']['captured']['sha256']
info=read(W/'build/masked-captured.stdout');assert info==prior['preflight_identities']['fixture-model']
p['preflight_identities']={'fixture-model':info}
p['expected_identity']={x['name']:copy.deepcopy(prior['expected_identity']['8192'])for x in p['case_specs']}
p['expected_identity']['profile-normal-mtp-8192'].update(mode='mtp',mtp_model=p['model_path'])
images=list((W/'build/images-captured').glob('*.hsaco'))
native,=[f for f in images if sha(f)=='c01bc61e12889382d01573c2415f58657a8167df43316b580074cce74658844e']
hint,=[f for f in images if sha(f)==proof['normal_hint_image_sha256']]
import importlib.util
module_spec=importlib.util.spec_from_file_location('actual_normal_artifact_custody',R/'tools/qualification/q8-weight-hint-normal-images.py')
import sys
sys.path.insert(0,str(R/'tools/qualification'))
module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
pins=dict(binary_sha256=sha(captured),contract_sha256=sha(W/'contract.json'),receipt_sha256=sha(W/'build/build-receipt.json'),native_image_sha256=sha(native))
static,selected=module.artifact_images(captured,W/'contract.json',W/'build/build-receipt.json',H/'actual-normal-artifact-images',**pins)
assert selected['native']==native.read_bytes()and selected['hint']==hint.read_bytes()
try:
 module.artifact_images(captured,W/'contract.json',W/'build/build-receipt.json',H/'must-not-exist-private-CU',**dict(pins,native_image_sha256='d7240da676142ef6ad7013ebf63a1e45e8acc52bf89f8d4f0dea6b735f017f3c'))
except ValueError:pass
else:raise AssertionError('Obsolete private CU image accepted as normal fallback')
static.update(native_fallback_image_sha256=sha(native),hint_image_sha256=sha(hint),original_private_CU_image_refused=True,
 reader_sha256=sha(R/'tools/qualification/q8-weight-hint-normal-images.py'),actual_saved_HSA_capture_checked=False)
(H/'actual-normal-artifact-static.json').write_text(json.dumps(static,indent=2)+'\n')
inputs={n:R/path for n,path in prior['local_inputs'].items()if n in ['tokens.json','reference-census.json','storage-inspect.py','indexer-word-model-trace.py','q8-weight-hint-model-trace.py']}
inputs.update({'fixture-model':captured,'expected-cu.hsaco':native,'expected-hint.hsaco':hint,
 'build-contract.json':W/'contract.json','build-receipt.json':W/'build/build-receipt.json',
 'core-case.py':H/'core-case.py','review.py':H/'review.py'})
for n in ['q8-weight-hint-normal-model-gates.py','q8-weight-hint-normal-images.py','hip_codeobjects.py','amdgpu_function_isa.py']:inputs[n]=R/'tools/qualification'/n
p['local_inputs']={n:str(f.relative_to(R))for n,f in inputs.items()}
p['staged_sha256']={n:sha(f)for n,f in inputs.items()};p['staged_sizes']={n:f.stat().st_size for n,f in inputs.items()}
p['source_sha256']={str(f.relative_to(R)):sha(f)for f in inputs.values()if f.suffix=='.py'}
p['expected_images']={k:dict(bytes=f.stat().st_size,sha256=sha(f))for k,f in [('cu',native),('hint',hint)]}
installed={row['path']:row for row in bp['installed_files']}
for row in prior['installed_files']:
 if row['path'].startswith(('/usr/','/opt/')):
  if row['path']in installed:assert row==installed[row['path']]
  installed[row['path']]=row
p['installed_files']=list(installed.values())
p['source_commit']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip()
source=(OLD/'window-runner.py').read_text()
for function,expected in [('validate_scope',{k:v for k,v in p.items()if k not in ['method_only_draft','predecessor_pending']}),('validate_preflight',p['preflight_identities'])]:
 node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==function)
 assign=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
 lines=source.splitlines(keepends=True);lines[assign.lineno-1:assign.end_lineno]=['    expected='+repr(expected)+'\n'];source=''.join(lines)
source,count=re.subn(r'if set\(expected\) != \{[^\n]+\}:','if set(expected) != '+repr(set(inputs))+':',source);assert count==1
old='env=dict(masked,LIE_DIAG_Q8_WEIGHT_CACHE_HINT=str(preflight_index))';assert source.count(old)==1
source=source.replace(old,'env=masked')
(H/'window-runner.py').write_text(source)
(H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(prior['label'],LABEL))
for key,n in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/n)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
binding=dict(passed=True,build_label=bp['label'],build_plan_sha256=sha(BUILD/'masked-build-plan.json'),
 strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],build_receipt_sha256=p['build_proof_sha256'],
 artifact_hashes_reverified=7662,normal_captured_binary_sha256=sha(captured),complete_images=39,
 remote_access=False,actual_model_request=False,future_grant=False)
(H/'build-binding.json').write_text(json.dumps(binding,indent=2)+'\n');print(json.dumps(binding))
