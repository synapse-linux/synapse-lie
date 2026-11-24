# SPDX-License-Identifier: MIT
"""Prepare the complete HC value-ownership comparison using the R565 keeper."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
H=Path(__file__).resolve().parent;R=H.parents[2]
P=H.parent/'r565-q2-panel-row-component';Q=H.parent/'r566-hc-moe-balanced-preparation'
OLD_HC=H.parent/'r501-hc-moe-issue-fence-component'
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(source,name):
    n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(source,name,text):
    old=function(source,name);assert source.count(old)==1
    return source.replace(old,text.rstrip()+'\n')
def put(name,text):
    with(H/name).open('x')as f:f.write(text)
receipt=read(R/'docs/development/validation/qwen-hc-moe-balanced-preparation-2026-10-29.json')
assert receipt['passed']and not receipt['GPU_used']
assert read(Q/'final-checks.json')['validation_record_sha256']==sha(R/'docs/development/validation/qwen-hc-moe-balanced-preparation-2026-10-29.json')
for n,d in receipt['source_sha256'].items():assert sha(R/n)==d,n
build=read(Q/'qualifier-result.json');assert sha(R/build['fixture']['path'])==build['fixture']['sha256']
old=read(P/'window-plan.json');hc=read(OLD_HC/'window-plan.json');label='lie-hc-moe-balanced-20261029-r567'
for name in ('launch-window.py','drive-window.py','replay.py','test-freeze.py'):
    put(name,(P/name).read_text())
put('core-case.py',(OLD_HC/'core-case.py').read_text())
put('external-check.py',(P/'external-check.py').read_text().replace(old['label'],label))
put('review.py',(R/'tools/qualification/review-hc-moe-balanced-window.py').read_text())
local=dict(fixture=build['fixture']['path'],**{'core-case.py':str((H/'core-case.py').relative_to(R)),
    'review.py':str((H/'review.py').relative_to(R))})
for name in ('review-hc-moe-balanced.py','review-hc-moe-wave-scale.py','review-hc-moe-register-even.py',
             'review-hc-moe-next.py','review-hc-moe-issue-fence-window.py'):
    local[name]='tools/qualification/'+name
image=build['image'];images={r:dict(sha256=image['sha256'],bytes=(R/image['path']).stat().st_size)for r in ('parent','candidate')}
for role in images:local['expected-'+role+'.hsaco']=image['path']
rows=[16,17,95,96,127,128,2047,2048,2049]+[2048]*3
raw_bytes=sum(40+2*(n*[10240,4,10240,12][s%4]+32)*[4,4,2,4][s%4]for n in rows for s in range(8))
plan=copy.deepcopy(old)
for key in ('analysis_source_sha256','previous_registry_event','previous_registry_sha256','method_checks_sha256',
            'predecessor','source_has_frozen_uncommitted_qualification_updates','live_state_verified_for_new_scope'):
    plan.pop(key,None)
plan.update(schema='synapse-lie.hc-moe-balanced.v1',label=label,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),method_only_draft=True,
    predecessor_pending=old['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
    min_memory_available_kib=16*1024**2,runtime_min_memory_available_kib=8*1024**2,min_disk_free_bytes=16*1024**3,
    operation_contract=hc['operation_contract'],numerical_contract=dict(operator='hc-moe-balanced-prepare',target='gfx1151',
        graph_grid=[2048,1,1],actual_arguments=dict(parent=16,candidate=16),images=images,
        fixture_binary_sha256=build['fixture']['sha256']),comparison_contract=copy.deepcopy(hc['comparison_contract']),
    array_archive_uncompressed_bytes=raw_bytes,loaded_images=images,
    image_role_purpose=dict(parent='selected issue-fence HC producer',candidate='balanced 8+2 value ownership'),
    graph_symbols=build['symbols'],function_symbols=build['symbols'],expected_image_sha256=image['sha256'],
    local_inputs=local,staged_sha256={n:sha(R/p)for n,p in local.items()},
    staged_sizes={n:(R/p).stat().st_size for n,p in local.items()},
    source_sha256={**receipt['source_sha256'],
        'tools/qualification/review-hc-moe-balanced-window.py':sha(R/'tools/qualification/review-hc-moe-balanced-window.py'),
        'tools/qualification/review-hc-moe-issue-fence-window.py':sha(R/'tools/qualification/review-hc-moe-issue-fence-window.py')},
    build_proof_sha256=sha(Q/'qualifier-result.json'),
    prior_CPU_static_preparation_sha256=sha(R/'docs/development/validation/qwen-hc-moe-balanced-preparation-2026-10-29.json'),
    hypothesis='Balance original per-value expert/shared preparation across256threads;all later norm/half/injection source and four barriers stay. Same original F16/F32 operands and complete operator;charge additional narrow requests,not a model throughput claim.')
plan['comparison_contract']['arms']=['selected-issue-fence','balanced-eight-plus-two']
runner=(P/'window-runner.py').read_text()
stage=function(runner,'stage_bundle');a=stage.index('    if set(expected) != ');z=stage.index(':\n',a)
runner=replace(runner,'stage_bundle',stage[:a]+'    if set(expected) != '+repr(set(local))+stage[z:])
runner=replace(runner,'validate_preflight','def validate_preflight(info):\n    if info != '+repr(build['masked_preflight'])+':\n        raise RuntimeError("fixture identity differs")')
scope=function(runner,'validate_scope')
node=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:plan[k]for k in ast.literal_eval(node.value)}
a=scope.index('    expected=');z=scope.index('\n',a)
runner=replace(runner,'validate_scope',scope[:a]+'    expected='+repr(expected)+scope[z:])
runner=replace(runner,'main',function(runner,'main').replace('review-q2-panel-native.py','review.py'))
put('window-runner.py',runner)
freeze=(P/'freeze-plan.py').read_text().replace("P = H.parent / 'r563-q2-panel-native-component'","P = H.parent / 'r565-q2-panel-row-component'").replace('after verified R563 retirement','after verified R565 retirement')
put('freeze-plan.py',freeze)
tests=(P/'test-method.py').read_text().replace("{'parent':14,'candidate':14,'pack':1}","{'parent':16,'candidate':16,'extra':1}")
tests=tests.replace(".replace('review-q2-panel-native.py','review-q2-weight-panel.py')",".replace('review.py','review-q2-weight-panel.py')")
tests=tests.replace("['review-q2-panel-native.py','expected-carry.hsaco','core-case.py']","['review-hc-moe-balanced.py','expected-candidate.hsaco','core-case.py']")
tests=tests.replace("target='review-q2-code-reuse.py'","target='review-hc-moe-next.py'")
put('test-method.py',tests)
collector=(P/'collect.py').read_text().replace("r/'review-q2-panel-native.py'","r/'review.py'")
a=collector.index("assert saved['full_array_pairs']");z=collector.index("for name,want in s['artifact_hashes'].items():assert sha(r/name)==want,name",a)
collector=collector[:a]+'''assert saved['exact_parent_array_pairs']==96 and len(saved['fp64_witnesses'])==12
assert sum(r['witness_values'] for r in saved['fp64_witnesses'])==737856
assert saved['changed_input_graph_replays']==3 and saved['timed_complete_array_checks']==32
assert saved['actual_loaded_images_exact'] and saved['shared_parent_candidate_image']
assert saved['graph_argument_values_checked']==32 and saved['graph_pointer_values_checked']==22
assert len(saved['paired_change_percent'])==6
'''+collector[z:]
put('collect.py',collector)
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py')]:plan[key]=sha(H/name)
put('method-draft.json',json.dumps(plan,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,staged_files=len(local),raw_bytes=raw_bytes,SSH_used=False,GPU_started=False)))
