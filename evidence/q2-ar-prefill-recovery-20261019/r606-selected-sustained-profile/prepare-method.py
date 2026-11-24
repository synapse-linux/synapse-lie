# SPDX-License-Identifier: MIT
"""Freeze a selected-build diagnostic scope; no new kernel or policy candidate."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];O=H.parent/'r605-q8-ar-weight-address-component'
LABEL='lie-selected-sustained-profile-20261030-r606'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(s,n):
    t=next(t for t in ast.parse(s).body if isinstance(t,ast.FunctionDef)and t.name==n)
    return ''.join(s.splitlines(keepends=True)[t.lineno-1:t.end_lineno])
def replace(s,n,v):return s.replace(function(s,n),v.rstrip()+'\n')
def put(n,s):(H/n).write_text(s)
assert not(H/'method-draft.json').exists()
build=read(H/'build-proof.json');assert build['passed']and not build['GPU_used']
for row in(build['binary'],build['vector_image']):assert sha(R/row['path'])==row['sha256']
local={'fixture-normal':build['binary']['path'],'expected-vector.hsaco':build['vector_image']['path'],
    'tokens.json':'evidence/q2-ar-prefill-recovery-20261019/r317-original-aa8k/tokens.json'}
for n in('core-case.py','review.py','stage-helpers.py'):local[n]=str((H/n).relative_to(R))
base=read(O/'window-plan.json');p=copy.deepcopy(base)
for k in('analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope'):p.pop(k,None)
model=read(H.parent/'r586-ssm-q8-buffer-normal8k/window-plan.json')
prof=read(H.parent/'r601-output-q8-address-model256k/window-plan.json')
installed=prof['installed_files']+[dict(path=prof['profiler_path'],sha256=prof['profiler_sha256'])]
p.update(schema='synapse-lie.selected-sustained-profile.v1',label=LABEL,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    method_only_draft=True,predecessor_pending=base['label'],predecessor_pending_plan_sha256=sha(O/'window-plan.json'),
    cases=['profile2k','profile8k'],case_specs=[dict(name='profile2k',depth=2048),dict(name='profile8k',depth=8192)],
    case_seconds=dict(profile2k=900,profile8k=900),whole_seconds=2400,
    fixture_argv={},fixture_names=['fixture-normal'],preflight_identities={'fixture-normal':build['build_info']},
    local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
    child_plans={},child_plan_sha256={},case_image_files={},graph_symbols={},array_archive_uncompressed_bytes=0,
    operation_contract=dict(original_model=True,normal_R584=True,profiles=2,physical_depths=[2048,8192],prefill_chunk=2048,AR_decode_calls_per_profile=128,
        C1=True,MTP=False,live_cache=False,RAM_cache=False,SSD_cache=False,profiler_overhead_invalidates_throughput=True,
        classify_every_model_kernel=True,per_step_router_calls=48,per_step_GDN_calls=36,token_divisor_from_actual_Embed=True),
    numerical_contract=dict(new_kernel=False,new_encoding=False,new_precision_narrowing=False,no_algorithm_change=True),
    comparison_contract=dict(kind='diagnostic selected-build context comparison',depths=[2048,8192],first_step_separate=True,first8_vs_last120=True,no_speedup_claim=True),
    loaded_images={r:{k:build['vector_image'][k]for k in('bytes','sha256')}for r in('parent','candidate')},
    image_role_purpose=dict(parent='selected native vector module',candidate='same selected native vector module;no candidate'),
    expected_image_sha256={'expected-vector.hsaco':build['vector_image']['sha256']},
    vector_image={k:build['vector_image'][k]for k in('bytes','sha256')},
    source_sha256={str((H/n).relative_to(R)):sha(H/n)for n in('core-case.py','review.py','stage-helpers.py')},
    build_proof_sha256=sha(H/'build-proof.json'),prior_CPU_static_preparation_sha256=sha(H/'build-proof.json'),
    min_disk_free_bytes=16*1024**3,min_memory_available_kib=16*1024**2,runtime_min_memory_available_kib=8*1024**2,
    model_inference=True,operator_performance_planned=False,performance_assessed=False,quality_assessed=False,
    fixed_environment=model['fixed_environment'],expected_identity=model['expected_identity'],
    installed_files=installed,profiler_path=prof['profiler_path'],profiler_sha256=prof['profiler_sha256'],
    raw_array_collection='No synthetic arrays. Retain full profiler CSV, physical input IDs, output IDs, logs and loaded images; rehash and replay the exact saved review after release.',
    hypothesis='Prior AR intake observes only one cold step. Trace128ordinary steps on exact selectedR584at2K/8K before another dominant-family variant;separate first-step/steady costs and gaps. Diagnostic,not throughput or ceiling.')
s=(O/'window-runner.py').read_text();f=function(s,'stage_bundle');a=f.index('    if set(expected) != ');z=f.index(':\n',a)
s=replace(s,'stage_bundle',f[:a]+'    if set(expected) != '+repr(set(local))+f[z:])
f=function(s,'validate_scope');node=next(n for n in ast.parse(f).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
keys=set(ast.literal_eval(node.value))|{'case_specs','vector_image','profiler_path','profiler_sha256','expected_identity','installed_files'}
expected={k:p[k]for k in keys};a=f.index('    expected=');z=f.index('\n',a);s=replace(s,'validate_scope',f[:a]+'    expected='+repr(expected)+f[z:])
s=replace(s,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("selected fixture identity differs")')
f=function(s,'precheck');f=f.replace('    return raw','    for row in p["installed_files"]:\n        if sha_file(row["path"])!=row["sha256"]:raise RuntimeError("installed profiler input changed")\n    return raw');s=replace(s,'precheck',f)
put('window-runner.py',s)
for n in('launch-window.py','drive-window.py','replay.py'):(H/n).write_bytes((O/n).read_bytes())
put('external-check.py',(O/'external-check.py').read_text().replace(base['label'],LABEL))
freezer=(O/'freeze-plan.py').read_text().replace("P = H.parent / 'r601-output-q8-address-model256k'","P = H.parent / 'r605-q8-ar-weight-address-component'")
freezer=freezer.replace("H.parent / 'r604-q8-ar-weight-address-qualifier/build-result.json'","H / 'build-proof.json'")
old=function(freezer,'closed_predecessor');a=old.index("    replay = read(");z=old.index("    assert plan['predecessor_pending']",a)
new=old[:a]+'''    replay=read(P/'remote-full-array-replay.json')
    assert replay['passed']and replay['identical_to_frozen_review']and not replay['GPU_used']
    assert replay['artifact_hashes_reverified_after_replay']and verified['full_array_CPU_replay']
    assert replay['artifact_hashes_verified']==strong['artifact_hashes']and len(strong['artifact_hashes'])==50
    assert read(P/'result.json')['passed']
'''+old[z:]
put('freeze-plan.py',replace(freezer,'closed_predecessor',new));put('test-freeze.py',(O/'test-freeze.py').read_text())
for field,n in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/n)
put('method-draft.json',json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_started=False,selected_binary=build['binary']['sha256'],cases=p['cases'])))
