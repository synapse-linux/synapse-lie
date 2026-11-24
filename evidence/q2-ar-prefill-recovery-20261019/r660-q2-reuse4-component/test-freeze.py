# SPDX-License-Identifier: MIT
"""CPU-only freeze refusals; synthetic live frames never authorize a GPU run."""
import ast
import copy
import importlib.util
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
spec=importlib.util.spec_from_file_location('hc_buffer_freeze',H/'freeze-plan.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
p=m.local_ready()
def function(path,name):
    return next(ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text()).body
                if isinstance(n,ast.FunctionDef) and n.name==name)
assert '==38' in (H/'freeze-plan.py').read_text() and 'rehashed in the fresh remote read' in (H/'freeze-plan.py').read_text().lower()
assert m.P.name=='r658-q2-grid4-component'
prior={'label':p['predecessor_pending']}
verified={'strong_sha256':'1'*64,'release_sha256':'2'*64}
live=dict(boot_id=p['boot_id'],kfd=[],registry_sha256='3'*64,
    strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],
    tail=dict(boot_id=p['boot_id'],event='window_release',label=prior['label'],
        strong_closure_sha256=verified['strong_sha256'],receipt_sha256=verified['release_sha256'],
        receipt='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+prior['label']+'/release.json',future_grant=False),
    model_stat=p['model_assets']['qwen']['stat'],memory_available_kib=p['min_memory_available_kib'],
    disk_free_bytes=p['min_disk_free_bytes'],CPU_mC=[50000],predecessor_artifacts=p['predecessor_artifact_hashes'])
m.accept_live(p,prior,verified,live)
refusals=[]
def reject(label,call):
    try:call()
    except (AssertionError,KeyError,ValueError,TypeError,FileNotFoundError):refusals.append(label)
    else:raise AssertionError('Invalid freeze frame accepted: '+label)
for key,bad_value in (('boot_id','changed'),('kfd',['123']),('strong_sha256','0'*64),
                      ('release_sha256','0'*64),('model_stat',{}),
                      ('memory_available_kib',p['min_memory_available_kib']-1),
                      ('disk_free_bytes',p['min_disk_free_bytes']-1),
                      ('CPU_mC',[]),('CPU_mC',[100001]),('CPU_mC',[-20001]),('predecessor_artifacts',{})):
    bad=copy.deepcopy(live);bad[key]=bad_value
    reject(key,lambda:m.accept_live(p,prior,verified,bad))
for key,bad_value in (('boot_id','changed'),('event','window_admission'),('label','other'),
                      ('strong_closure_sha256','0'*64),('receipt_sha256','0'*64),
                      ('receipt','/tmp/other.json'),('future_grant',True)):
    bad=copy.deepcopy(live);bad['tail'][key]=bad_value
    reject('tail-'+key,lambda:m.accept_live(p,prior,verified,bad))
# This actual predecessor is still uncollected. The freezer must refuse it
# rather than treating an admission or observed frontier as a release.
if not (m.P/'verification.json').exists():
    reject('actual-unclosed-or-uncollected-R623',lambda:m.closed_predecessor(p))
base='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label']
tree=ast.parse((H/'external-check.py').read_text())
assigns={n.targets[0].id:ast.literal_eval(n.value.args[0]) for n in tree.body
    if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)
    and n.targets[0].id in ('base','registry')}
assert assigns==dict(base=base,registry=p['registry_path'])
out=dict(passed=True,CPU_only=True,GPU_used=False,admission=False,
    refusal_count=len(refusals),refusals=refusals,actual_local_readiness_checked=True,
    exact_model_predecessor_closure_gate_preserved=True,external_checker_scope_exact=True,
    plan_sha256=m.sha(H/'method-draft.json'))
(H/'freeze-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
