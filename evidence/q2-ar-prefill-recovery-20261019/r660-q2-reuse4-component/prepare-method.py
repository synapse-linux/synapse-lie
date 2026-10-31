# SPDX-License-Identifier: MIT
"""Bind the actual R659 client to the exercised R658 one-operator keeper."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r658-q2-grid4-component';PREP=E/'r659-q2-reuse4-preparation'
LABEL='lie-q2-reuse4-20261031-r660';CASE='native-reuse4'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(text,name):
    n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(text.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(text,name,new):
    old=function(text,name);assert text.count(old)==1
    return text.replace(old,new.rstrip()+'\n',1)
assert not(H/'method-draft.json').exists()
prep=read(PREP/'result.json');audit=read(PREP/'static-audit.json')
assert prep['passed'] and read(PREP/'verification.json')['passed']and not prep['GPU_used']
for name,want in prep['source_sha256'].items():assert sha(R/name)==want,name
client=copy.deepcopy(prep['binary']);assert sha(R/client['path'])==client['sha256']
client['build_info']=prep['build_info'];client['images']={}
for role,key in [('parent','original'),('candidate','candidate')]:
    path=R/audit[key+'_image']
    assert sha(path)==audit[key+'_sha256']
    symbol=audit['candidate_symbol']if role=='candidate'else read(E/'r656-selected-kernel-intake/q2-current.json')['symbol']
    client['images'][role]=dict(path=str(path.relative_to(R)),sha256=sha(path),bytes=path.stat().st_size,
        symbol=symbol,display_name=subprocess.check_output(['c++filt',symbol],text=True).strip())
build=dict(passed=True,GPU_used=False,numerical_GPU_execution=False,numerical_objects_reused_exact=True,
    client=client,prior_preparation_sha256=sha(PREP/'result.json'),source_sha256=prep['source_sha256'])
(H/'build-receipt.json').write_text(json.dumps(build,indent=2)+'\n')
for name in ['launch-window.py','drive-window.py']:(H/name).write_bytes((OLD/name).read_bytes())
(H/'core-case.py').write_text((OLD/'core-case.py').read_text().replace('native-grid4',CASE))
local={'core-case.py':str((H/'core-case.py').relative_to(R)),'fixture':client['path']}
for name in ['review-q2-reuse4-window.py','review-q2-reuse4.py','review-q2-grid4.py',
             'review-q2-code-reuse.py','q2-array-oracle.py','review-attention-mask-union-run.py']:
    local[name]='tools/qualification/'+name
for role,pin in client['images'].items():local['expected-'+role+'.hsaco']=pin['path']
copies={name:name for name in local if name not in ['core-case.py','review-q2-reuse4-window.py']}
contract=dict(operator='q2-reuse4',target='gfx1151',m=2560,logical_k=640,physical_k=768,
    tile_rows=48,threads=256,graph_grid=[20,657,1],fixture_binary_sha256=client['sha256'],
    original_argument_prefix=12,candidate_arguments=13,
    candidate_descriptor_argument=dict(index=12,bytes=4,offset=96,kernarg_bytes=100),
    images={role:{k:pin[k]for k in ['sha256','bytes','symbol','display_name']}for role,pin in client['images'].items()})
child=dict(schema='synapse-lie.q2-reuse4-component.v1',cases=['fixture'],operator='q2-reuse4',reference='native',
    fixture_argv=['./fixture','--qualify','arrays.bin.gz'],numerical_contract=contract,
    model_inference=False,quality_assessed=False,normal_default_changed=False,future_grant=False,
    staged_sha256={dest:sha(R/local[src])for dest,src in copies.items()},
    staged_sizes={dest:(R/local[src]).stat().st_size for dest,src in copies.items()})
(H/'component.json').write_text(json.dumps(child,sort_keys=True,indent=2)+'\n')
local['component.json']=str((H/'component.json').relative_to(R))
scope=dict(case=CASE,directory=CASE,comparison_id=1,binary='fixture',plan_file='component.json',
    plan_sha256=sha(H/'component.json'),copies=copies,
    function_symbols={role:pin['symbol']for role,pin in client['images'].items()})
prior=read(OLD/'window-plan.json');p=copy.deepcopy(read(OLD/'method-draft.json'))
p.update(schema='synapse-lie.q2-reuse4-window.v1',label=LABEL,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    source_has_frozen_uncommitted_qualification_updates=True,method_only_draft=True,
    predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(OLD/'window-plan.json'),
    cases=[CASE],case_seconds={CASE:600},whole_seconds=1800,per_command_seconds=600,
    component_specs=[scope],local_inputs=local,
    loaded_images={role:{k:pin[k]for k in ['sha256','bytes']}for role,pin in client['images'].items()},
    staged_sha256={n:sha(R/path)for n,path in local.items()},
    staged_sizes={n:(R/path).stat().st_size for n,path in local.items()},
    build_proof_sha256=sha(H/'build-receipt.json'),
    prior_CPU_static_preparation_sha256=sha(PREP/'result.json'),
    hypothesis='Use the original native coordinates for physical descriptor groups without repeated low16 expert IDs and group4 coordinates for groups with reuse. No numerical, format, tile width, mirror, packing or normal model change.',
    predecessor_artifact_hashes=read(OLD/prior['label']/'strong-closure.json')['artifact_hashes'])
p['operation_contract']['changed_descriptor_graph_replays']=3
p['comparison_contract']['selector_overhead_included']=True
p['comparison_contract']['context_or_pattern_selector_fitted']=False
runner=(OLD/'window-runner.py').read_text()
stage=function(runner,'stage_bundle');a=stage.index('    if set(expected) != ');z=stage.index(':\n',a)
stage=stage[:a]+'    if set(expected) != '+repr(set(local))+stage[z:]
runner=replace(runner,'stage_bundle',stage)
runner=replace(runner,'validate_preflight','def validate_preflight(info,name="fixture"):\n    expected='+repr({'fixture':client['build_info']})+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
scope_source=function(runner,'validate_scope')
node=next(n for n in ast.parse(scope_source).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={key:p[key]for key in ast.literal_eval(node.value)}
a=scope_source.index('    expected=');z=scope_source.index('\n',a)
scope_source=scope_source[:a]+'    expected='+repr(expected)+scope_source[z:]
runner=replace(runner,'validate_scope',scope_source)
runner=replace(runner,'main',function(runner,'main').replace('review-q2-grid4-window.py','review-q2-reuse4-window.py'))
(H/'window-runner.py').write_text(runner)
(H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(prior['label'],LABEL))
freeze=(OLD/'freeze-plan.py').read_text().replace("P = H.parent / 'r655-ssm-grid4-normal8k'","P = H.parent / 'r658-q2-grid4-component'")
freeze=freeze.replace('verified R655 retirement','verified R658 retirement')
gate=function(freeze,'closed_predecessor')
gate=gate.replace("P/'exact-replay-thermal/result.json'","P/'replay-CPU-thermal/result.json'")
gate=gate.replace("==len(strong['artifact_hashes'])==148","==len(strong['artifact_hashes'])==38")
gate=gate.replace("    for name,want in strong['artifact_hashes'].items():\n        file=R/prior['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else root/name\n        assert sha(file)==want,name",
    "    assert replay['all_artifact_hashes']==strong['artifact_hashes']==plan['predecessor_artifact_hashes']\n    for name,want in strong['artifact_hashes'].items():\n        if name.endswith('/arrays.bin.gz'):continue  # Rehashed in the fresh remote read below.\n        assert sha(root/name)==want,name")
assert '==38' in gate and '==148' not in gate and 'all_artifact_hashes' in gate
freeze=replace(freeze,'closed_predecessor',gate)
accept=function(freeze,'accept_live')
accept += "\n    assert live['predecessor_artifacts']==plan['predecessor_artifact_hashes']\n"
freeze=replace(freeze,'accept_live',accept)
freeze=freeze.replace(" disk_free_bytes=shutil.disk_usage(receipt.parent).free,CPU_mC=cpu)))",
    " disk_free_bytes=shutil.disk_usage(receipt.parent).free,CPU_mC=cpu,\n predecessor_artifacts={name:hashlib.file_digest((receipt.parent/name).open('rb'),'sha256').hexdigest()for name in PRIOR_FILES})))")
freeze=freeze.replace(".replace('MODEL', repr(plan['model_path']))",".replace('MODEL', repr(plan['model_path'])).replace('PRIOR_FILES',repr(list(plan['predecessor_artifact_hashes'])))")
(H/'freeze-plan.py').write_text(freeze)
test=(OLD/'test-method.py').read_text().replace("OLD=H.parent/'r631-q2-code-address-component'","OLD=H.parent/'r658-q2-grid4-component'")
a=test.index('main=source_function(');z=test.index('assert ast.dump',a)
test=test[:a]+"main=source_function((OLD/'window-runner.py').read_text(),'main').replace('review-q2-grid4-window.py','review-q2-reuse4-window.py')\n"+test[z:]
test=test.replace("target='review-q2-grid4-window.py'","target='review-q2-reuse4-window.py'")
(H/'test-method.py').write_text(test)
test=(OLD/'test-freeze.py').read_text()
test=test.replace("assert function(H/'freeze-plan.py','closed_predecessor')==function(H.parent/'r655-ssm-grid4-normal8k/freeze-plan.py','closed_predecessor')",
    "assert '==38' in (H/'freeze-plan.py').read_text() and 'rehashed in the fresh remote read' in (H/'freeze-plan.py').read_text().lower()")
test=test.replace("m.P.name=='r655-ssm-grid4-normal8k'","m.P.name=='r658-q2-grid4-component'")
test=test.replace("disk_free_bytes=p['min_disk_free_bytes'],CPU_mC=[50000])", "disk_free_bytes=p['min_disk_free_bytes'],CPU_mC=[50000],predecessor_artifacts=p['predecessor_artifact_hashes'])")
test=test.replace("('CPU_mC',[-20001])):","('CPU_mC',[-20001]),('predecessor_artifacts',{})):")
(H/'test-freeze.py').write_text(test)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
                   ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
p['source_sha256']=dict(prep['source_sha256'])
p['source_sha256']['tools/qualification/review-q2-reuse4-window.py']=sha(R/'tools/qualification/review-q2-reuse4-window.py')
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
(H/'method-adaptation.json').write_text(json.dumps(dict(donor=str(OLD.relative_to(R)),
    donor_source_sha256={x:sha(OLD/x)for x in ['window-runner.py','freeze-plan.py','test-method.py','test-freeze.py']},
    ownership_helpers_unchanged=True,predecessor_scope='R658 38 artifacts; 37 local rehashes plus all38 fresh remote rehashes',
    leases_waived=True,future_grant=False),indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,cases=[CASE],staged_files=len(local),whole_seconds=1800)))
