# SPDX-License-Identifier: MIT
"""Prepare the one addressing-axis fixture with the unchanged R563 keeper."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2]
O=H.parent/'r563-q2-panel-native-component';Q=H.parent/'r564-q2-panel-row-coordinates'
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(source,name):
    n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
    return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(source,name,text):
    old=function(source,name);assert source.count(old)==1
    return source.replace(old,text.rstrip()+'\n')
def put(name,text):
    with (H/name).open('x') as f:f.write(text)
receipt=read(R/'docs/development/validation/qwen-q2-panel-row-coordinate-preparation-2026-10-29.json')
assert receipt['passed'] and not receipt['GPU_used']
for name,digest in receipt['source_sha256'].items():assert sha(R/name)==digest,name
build=read(Q/'qualifier-result.json');assert sha(R/build['fixture']['path'])==build['fixture']['sha256']
old=read(O/'window-plan.json');label='lie-q2-panel-row-20261029-r565'
for name in ('core-case.py','launch-window.py','drive-window.py','replay.py','collect.py','test-freeze.py','test-method.py'):
    put(name,(O/name).read_text())
put('external-check.py',(O/'external-check.py').read_text().replace(old['label'],label))
plan=copy.deepcopy(old)
for key in ('analysis_source_sha256','previous_registry_event','previous_registry_sha256','method_checks_sha256',
            'predecessor','source_has_frozen_uncommitted_qualification_updates','live_state_verified_for_new_scope'):
    plan.pop(key,None)
local=dict(plan['local_inputs']);local['fixture']=build['fixture']['path']
local['core-case.py']=str((H/'core-case.py').relative_to(R))
images={};symbols={}
isa=read(Q/'ISA-proof.json');pack=read(H.parent/'r549-q2-weight-panel-preparation/ISA-proof.json')
for role,key in [('parent','CONTROL'),('candidate','CANDIDATE'),('carry','PACK')]:
    image=build['images'][key];local['expected-'+role+'.hsaco']=image['path']
    symbols['pack' if role=='carry' else role]=pack['rows']['pack']['symbol'] if role=='carry' else isa['entries']['native' if role=='parent' else 'candidate']['metadata']['.name']
    images[role]=dict(sha256=image['sha256'],bytes=image['bytes'])
contract=copy.deepcopy(old['numerical_contract']);contract.update(images=images,fixture_binary_sha256=build['fixture']['sha256'])
plan.update(label=label,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
    method_only_draft=True,predecessor_pending=old['label'],predecessor_pending_plan_sha256=sha(O/'window-plan.json'),
    operation_contract=receipt['planned_GPU'],numerical_contract=contract,loaded_images=images,
    image_role_purpose=build['image_role_purpose'],graph_symbols=symbols,
    expected_image_sha256={k:v['sha256'] for k,v in images.items()},local_inputs=local,
    staged_sha256={n:sha(R/p) for n,p in local.items()},staged_sizes={n:(R/p).stat().st_size for n,p in local.items()},
    source_sha256=receipt['source_sha256'],build_proof_sha256=sha(Q/'qualifier-result.json'),
    prior_CPU_static_preparation_sha256=sha(R/'docs/development/validation/qwen-q2-panel-row-coordinate-preparation-2026-10-29.json'),
    hypothesis='Encode original expert/row outside the unchanged K loop;same panel addresses and original Q2/Q8 math. Exact native/row-coordinate complete outputs,graph refresh and matched48bank consumer timing;no model/default/memory-saving claim.')
runner=(O/'window-runner.py').read_text()
scope=function(runner,'validate_scope')
node=next(n for n in ast.parse(scope).body[0].body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:plan[k] for k in ast.literal_eval(node.value)}
a=scope.index('    expected=');z=scope.index('\n',a)
runner=replace(runner,'validate_scope',scope[:a]+'    expected='+repr(expected)+scope[z:])
put('window-runner.py',runner)
freeze=(O/'freeze-plan.py').read_text().replace("P = H.parent / 'r559-q2-panel-short-model256k'","P = H.parent / 'r563-q2-panel-native-component'")
fn=function(freeze,'closed_predecessor');a=fn.index('        replay = read(');z=fn.index("    assert plan['predecessor_pending']",a)
fn=fn[:a]+'''        replay = read(P / 'remote-full-array-replay.json')
        assert replay['passed'] and replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay']
        assert replay['artifact_hashes_verified'] == strong['artifact_hashes']
        assert len(replay['artifact_hashes_verified']) == verified['artifact_hashes_verified'] == 30
        assert replay['full_array_cpu_replay']['passed'] and replay['GPU_used'] is False
        assert replay['full_array_cpu_replay']['plan_sha256'] == sha(P / 'window-plan.json')
'''+fn[z:]
freeze=replace(freeze,'closed_predecessor',fn).replace('after verified R523 retirement','after verified R563 retirement')
put('freeze-plan.py',freeze)
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py')]:plan[key]=sha(H/name)
put('method-draft.json',json.dumps(plan,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,staged_files=len(local),SSH_used=False,GPU_started=False)))
