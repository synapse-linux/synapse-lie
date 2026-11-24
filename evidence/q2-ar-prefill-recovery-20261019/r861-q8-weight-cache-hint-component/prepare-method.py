# SPDX-License-Identifier: MIT
"""Reuse conditioned Q8 ownership/oracle, bind actual R860 numerical images."""
import ast,copy,hashlib,json,subprocess,shutil
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r743-q8-cu-mode-component';B=E/'r860-q8-weight-cache-hint-finish'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_bytes())
assert not(H/'method-draft.json').exists()
bp=read(B/'masked-build-plan.json');v=read(B/'verification.json');assert v['passed'] and v['external_passed']
w=B/bp['label']/'workspace';proof=read(w/'build/build-receipt.json')
assert proof['passed'] and proof['actual_CTests']==15 and proof['reused_numerical_HIP_units']==2 and proof['actual_numerical_HIP_units']==0
assert read(B/'post-review/weight-domain-proof.json')['passed']
binary=w/proof['binary']['path'];assert sha(binary)==proof['binary']['sha256']
for name in ['launch-window.py','drive-window.py','collect.py','replay.py','core-case.py','test-method.py']:
 shutil.copyfile(O/name,H/name)
(H/'review.py').write_text((O/'review.py').read_text().replace('q8-cu-mode','q8-weight-cache-hint'))
local={'fixture-numerical':str(binary.relative_to(R)),'core-case.py':str((H/'core-case.py').relative_to(R)),'review.py':str((H/'review.py').relative_to(R))}
for name in ['review-q8-weight-cache-hint.py','q8-weight-cache-hint-client-compose.py','review-q8-subwave-pairs.py','review-q8-k-row-pairs.py','review-q8-fixed-k.py']:
 local[name]='tools/qualification/'+name
images={};symbols={}
for role,audit_role in [('parent','control'),('candidate','candidate')]:
 path=w/'build/numerical/machine-audit'/(audit_role+'-images/co00.hsaco')
 images[role]=dict(bytes=path.stat().st_size,sha256=sha(path))
 local['expected-'+role+'.hsaco']=str(path.relative_to(R))
 symbols['native' if role=='parent'else 'candidate']=proof['numerical_audit']['roles'][audit_role]['notes']['fields']['.name']
child=dict(schema='synapse-lie.q8-weight-cache-hint-component.v1',performance_assessed=False,
 staged_sha256={},graph_symbols=symbols,loaded_images=images)
p=copy.deepcopy(read(O/'window-plan.json'))
for key in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope','reader_verification_sha256','predecessor_artifact_hashes']:
 p.pop(key,None)
p.update(schema='synapse-lie.q8-weight-cache-hint-window.v1',label='lie-q8-weight-cache-hint-20261107-r861',method_only_draft=True,
 predecessor_pending=bp['label'],predecessor_pending_plan_sha256=sha(B/'masked-build-plan.json'),
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
 installed_files=bp['installed_files'],boot_id=bp['boot_id'],model_assets=bp['model_assets'],registry_path=bp['registry_path'],
 preflight_identities={'fixture-numerical':proof['binary']['build_info']},child_plans={'numerical':child},
 child_plan_sha256={'numerical':hashlib.sha256((json.dumps(child,sort_keys=True,indent=2)+'\n').encode()).hexdigest()},
 loaded_images={'numerical':images},graph_symbols=symbols,
 expected_image_sha256={'expected-'+role+'.hsaco':row['sha256']for role,row in images.items()},
 image_role_purpose={'numerical':'Actual R858 selected-CU control and hinted numerical objects imported unchanged by R860. Full-image/ABI/function audit; no numerical build in GPU scope.'},
 build_proof_sha256=sha(w/'build/build-receipt.json'),prior_CPU_static_preparation_sha256=sha(B/'post-review/weight-domain-proof.json'),
 source_sha256={path:sha(R/path)for path in local.values()if Path(path).suffix=='.py'},
 hypothesis='Same original Q8_0 weights/Q8_1 input, selected two-wave CU geometry and ordered arithmetic; only weight-code/scale non-temporal hints differ. Saved IR and machine bytes bind weight-only changes. Compare both reached K2560/M16384 and M13312 complete conditioned graph operators; no speed or DRAM assumption.',
 authorization='Standing owner authorization for .157 optimization tests, CPU100C, GLM off, owner-waived FDs/ports. One bounded synthetic original-Q8 operator qualification, no model inference, build/install/tuning/cleanup/deployment/default/future grant.')
p['numerical_contract']['operator']='q8-weight-cache-hint'
p['numerical_contract'].update(weight_only_non_temporal_hint=True,native_CU_mode=True,candidate_CU_mode=True)
def function(source,name):
 n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
 return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
s=(O/'window-runner.py').read_text()
b=function(s,'stage_bundle');a=b.index('    if set(expected) != ');z=b.index(':\n',a)
s=s.replace(b,b[:a]+'    if set(expected) != '+repr(set(local))+b[z:])
b=function(s,'validate_scope');node=next(n for n in ast.parse(b).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:p[k]for k in ast.literal_eval(node.value)};a=b.index('    expected=');z=b.index('\n',a)
s=s.replace(b,b[:a]+'    expected='+repr(expected)+b[z:])
b=function(s,'validate_preflight');s=s.replace(b,'def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")\n')
(H/'window-runner.py').write_text(s)
(H/'external-check.py').write_text((O/'external-check.py').read_text().replace(read(O/'window-plan.json')['label'],p['label']))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
s=(O/'freeze-plan.py').read_text().replace("B=E/'r742-q8-cu-mode-build'","B=E/'r860-q8-weight-cache-hint-finish'")
s=s.replace("run/'workspace/build-receipt.json'","run/'workspace/build/build-receipt.json'")
s=s.replace("proof['numerical_translation_units_compiled']==1 and proof['candidate_recompiled'] and proof['actual_CTests']==8","proof['reused_numerical_HIP_units']==2 and proof['actual_numerical_HIP_units']==0 and proof['actual_CTests']==15")
(H/'freeze-plan.py').write_text(s)
# Bound metadata extraction before the existing complete raw-array replay.
s=(H/'collect.py').read_text()
s=s.replace("with tarfile.open(H/'metadata.tar.gz') as archive:archive.extractall(H,filter='data')",'''with tarfile.open(H/'metadata.tar.gz') as archive:
    members=archive.getmembers();assert len(members)<1000
    assert sum(x.size for x in members)<128*1024**2
    assert all((x.isdir()or x.isfile())and not x.name.startswith('/')and '..'not in Path(x.name).parts and Path(x.name).parts[0]==p['label']for x in members)
    assert len({x.name for x in members})==len(members)
    assert not(H/p['label']).exists()
    archive.extractall(H,filter='data')''')
(H/'collect.py').write_text(s)
print(json.dumps(dict(passed=True,GPU_used=False,staged_files=len(local),actual_CTests_passed=15,raw_archive_bytes=p['array_archive_uncompressed_bytes'])))
