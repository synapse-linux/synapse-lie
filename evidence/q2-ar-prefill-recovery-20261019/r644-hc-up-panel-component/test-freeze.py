# SPDX-License-Identifier: MIT
"""Actual prior closure plus synthetic live-frame refusals; no GPU admission."""
import ast
import copy
import importlib.util
import json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
spec=importlib.util.spec_from_file_location('panel_freeze_CPU',H/'freeze-plan.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
p=m.local_ready();prior,verified=m.closed_predecessor(p)
assert m.P.name=='r641-attention-wave-model256k'
assert verified['artifact_hashes_verified']==147
lookup=json.loads((H/'initial-readonly-lookup.json').read_bytes());assert lookup['actual_exit_code']==0
live=json.loads(lookup['stdout']);m.accept_live(p,prior,verified,live)
refused=[]
def reject(label,call):
    try:call()
    except (AssertionError,KeyError,ValueError,TypeError,OSError):refused.append(label)
    else:raise AssertionError('Invalid fresh frame accepted: '+label)
for key,value in [('boot_id','changed'),('kfd',['123']),('strong_sha256','0'*64),('release_sha256','0'*64),
    ('model_stat',{}),('memory_available_kib',p['min_memory_available_kib']-1),
    ('disk_free_bytes',p['min_disk_free_bytes']-1),('CPU_mC',[]),('CPU_mC',[100001]),('CPU_mC',[-20001])]:
    bad=copy.deepcopy(live);bad[key]=value;reject(key,lambda:m.accept_live(p,prior,verified,bad))
for key,value in [('boot_id','changed'),('event','window_admit'),('label','other'),
    ('strong_closure_sha256','0'*64),('receipt_sha256','0'*64),('receipt','/tmp/other.json'),('future_grant',True)]:
    bad=copy.deepcopy(live);bad['tail'][key]=value;reject('tail-'+key,lambda:m.accept_live(p,prior,verified,bad))
base='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label']
tree=ast.parse((H/'external-check.py').read_text())
values={n.targets[0].id:ast.literal_eval(n.value.args[0]) for n in tree.body if isinstance(n,ast.Assign)
    and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('base','registry')}
assert values==dict(base=base,registry=p['registry_path'])
out=dict(passed=True,CPU_only=True,GPU_used=False,admission=False,refusal_count=len(refused),refusals=refused,
    actual_local_readiness_checked=True,actual_R641_147_artifacts_and_exact_replay_reverified=True,
    external_checker_scope_exact=True,plan_sha256=m.sha(H/'method-draft.json'),
    source_sha256={n:m.sha(H/n) for n in ('freeze-plan.py','test-freeze.py')})
(H/'freeze-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
