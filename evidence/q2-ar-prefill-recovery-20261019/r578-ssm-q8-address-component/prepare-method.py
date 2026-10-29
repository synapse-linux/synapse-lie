# SPDX-License-Identifier: MIT
"""Derive only the SSM case/stage scope; preserve the latest owned lifecycle."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
O=H.parent/'r573-q2-tile32-component';Q=H.parent/'r577-ssm-q8-address-qualifier'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def function(s,name):
    n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ''.join(s.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(s,name,new):return s.replace(function(s,name),new.rstrip()+'\n')

receipt=read(R/'docs/development/validation/qwen-ssm-q8-address-qualifier-2026-10-29.json')
assert receipt['passed'] and not receipt['GPU_used']
for n,w in receipt['source_sha256'].items():assert sha(R/n)==w,n
label='lie-ssm-q8-address-20261029-r578';old=read(O/'window-plan.json')
for name in ('launch-window.py','drive-window.py','replay.py','test-freeze.py'):
    (H/name).write_bytes((O/name).read_bytes())
(H/'external-check.py').write_text((O/'external-check.py').read_text().replace(old['label'],label))
local={name:str((H/name).relative_to(R)) for name in ('core-case.py','review.py')}
for name in ('review-ssm-q8-byte-transport.py','review-ssm-q8-native-address.py','review-ssm-register-b.py','review-ssm-wave16.py'):
    local[name]='tools/qualification/'+name
for name,row in receipt['fixtures'].items():local['fixture-'+name]=row['path']
for name in ('raw','numerical'):
    row=receipt['images']['raw' if name=='raw' else 'global32'];local['expected-'+name+'.hsaco']=row['path']
symbols=receipt['symbols'];child_plans={};child_shas={};image_files={}
for name in ('raw','global32','buffer32'):
    image='raw' if name=='raw' else 'numerical';file='expected-'+image+'.hsaco';image_files[name]=file
    loaded={role:dict(sha256=sha(R/local[file]),bytes=(R/local[file]).stat().st_size) for role in ('parent','candidate')}
    p=dict(schema='synapse-lie.ssm-q8-byte-transport.v1' if name=='raw' else 'synapse-lie.ssm-q8-native-address-component.v1',
        cases=['fixture'],performance_assessed=False,operator_performance_planned=name!='raw',
        staged_sha256={},loaded_images=loaded)
    if name=='raw':p['source_bytes']=44564480
    else:p.update(comparison_id=1 if name=='global32' else 2,array_encoding='interleaved-16k-v1',
        function_symbols=dict(parent=symbols['NATIVE'],candidate=symbols['GLOBAL' if name=='global32' else 'BUFFER'],boundary=symbols['BOUNDARY']))
    child_plans[name]=p;child_shas[name]=hashlib.sha256((json.dumps(p,sort_keys=True,indent=2)+'\n').encode()).hexdigest()

plan=copy.deepcopy(old)
for key in ('analysis_source_sha256','previous_registry_event','previous_registry_sha256','method_checks_sha256',
    'predecessor','source_has_frozen_uncommitted_qualification_updates','live_state_verified_for_new_scope'):
    plan.pop(key,None)
plan.update(schema='synapse-lie.ssm-q8-address-window.v1',label=label,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    method_only_draft=True,predecessor_pending=old['label'],predecessor_pending_plan_sha256=sha(O/'window-plan.json'),
    cases=['raw','global32','buffer32'],case_seconds=dict(raw=180,global32=900,buffer32=900),whole_seconds=3000,
    fixture_argv={name:['../fixture-'+name,'--qualify','arrays.bin.gz'] for name in child_plans},
    fixture_names=['fixture-raw','fixture-global32','fixture-buffer32'],
    preflight_identities={'fixture-'+k:v['build_info'] for k,v in receipt['fixtures'].items()},
    local_inputs=local,staged_sha256={n:sha(R/p) for n,p in local.items()},staged_sizes={n:(R/p).stat().st_size for n,p in local.items()},
    child_plans=child_plans,child_plan_sha256=child_shas,case_image_files=image_files,
    operation_contract=receipt['planned_GPU'],numerical_contract=dict(operator='ssm-original-q8-address',m=16384,k=2560,channels=10240,taps=4,
        original_kernel_argument_bytes=160,original_K16_order=True,no_precision_or_layout_change=True),
    comparison_contract=dict(arms=['native64','global32','buffer32'],timing_scope='complete projection plus convolution boundary; buffer resource setup included; no CPU oracle/transfer time',
        pairs_per_variant=8,warmup_pairs=2,measured_pairs=6,conditioning_calls_per_arm=24,all_samples_retained=True,minimum_gain_threshold=None),
    array_archive_uncompressed_bytes=10314300288,
    loaded_images={k:v['loaded_images'] for k,v in child_plans.items()},
    image_role_purpose=dict(raw='all original integer Q8 bytes/alignment; no timing',numerical='complete original arithmetic; address-only variants'),
    graph_symbols=symbols,expected_image_sha256={n:sha(R/local[n]) for n in ('expected-raw.hsaco','expected-numerical.hsaco')},
    source_sha256=receipt['source_sha256'],build_proof_sha256=sha(Q/'build-result.json'),prior_CPU_static_preparation_sha256=sha(R/'docs/development/validation/qwen-ssm-q8-address-qualifier-2026-10-29.json'),
    hypothesis='Only original Q8 weight addressing changes. Native64 is complete-byte-identical to selected native; both offset32 arms preserve the original numerical body/full160byteABI. Static220to211VGPR is not a speed claim.')
runner=(O/'window-runner.py').read_text()
stage=function(runner,'stage_bundle');a=stage.index('    if set(expected) != ');z=stage.index(':\n',a)
stage=stage[:a]+'    if set(expected) != '+repr(set(local))+stage[z:]
stage=stage.replace("name == 'fixture'","name.startswith('fixture-')");runner=replace(runner,'stage_bundle',stage)
scope=function(runner,'validate_scope')
node=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='expected' for t in n.targets))
keys=list(ast.literal_eval(node.value))+['fixture_names','preflight_identities','child_plans','child_plan_sha256','case_image_files']
expected={k:plan[k] for k in keys};a=scope.index('    expected=');z=scope.index('\n',a)
scope=scope[:a]+'    expected='+repr(expected)+scope[z:];scope=scope.replace('frozen complete-Q2 scope differs','frozen original-Q8 SSM scope differs')
runner=replace(runner,'validate_scope',scope)
runner=replace(runner,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(plan['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
main=function(runner,'main')
main=main.replace("for name in ('fixture',):","for name in p['fixture_names']:")
main=main.replace("        info = json.loads((root/'fixture-preflight.log').read_text())\n        validate_preflight(info)",
    "            validate_preflight(json.loads(check.stdout),name)")
runner=replace(runner,'main',main);(H/'window-runner.py').write_text(runner)
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py')]:plan[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(plan,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,stage_members=len(local),cases=plan['cases'])) )
