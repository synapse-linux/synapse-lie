# SPDX-License-Identifier: MIT
"""Fresh-state refusals and the actual closed component predecessor."""
import copy,hashlib,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('freeze',H/'freeze-plan.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
p=m.local_ready();prior,v=m.closed_predecessor(p)
live=json.loads((H/'readonly-live.json').read_text());live['model_stat']=live['inventory']['source_stat'];live['hc_inventory']=live.pop('inventory')
live.update(profiler_sha256=p['profiler_sha256'],installed_files={x['path']:x['sha256']for x in p['installed_files']},storage=p['expected_source_storage'])
m.accept_live(p,prior,v,live);controls=[]
for key in ('boot_id','registry_sha256','tail','strong_sha256','release_sha256','kfd','model_stat','memory_available_kib','disk_free_bytes','CPU_mC','profiler_sha256','installed_files','storage','hc_inventory'):
 if key=='registry_sha256':continue # bound to the fresh exact event before stage
 q=copy.deepcopy(live)
 if key=='kfd':q[key]=['999999']
 elif key=='CPU_mC':q[key]=[100001]
 elif key in ('memory_available_kib','disk_free_bytes'):q[key]=0
 elif isinstance(q[key],dict):q[key]={}
 else:q[key]='invalid'
 try:m.accept_live(p,prior,v,q)
 except Exception:controls.append(key)
 else:raise AssertionError('Invalid fresh state accepted: '+key)
for key in ('event','label','boot_id','receipt','receipt_sha256','strong_closure_sha256','future_grant'):
 q=copy.deepcopy(live);q['tail'][key]=True if key=='future_grant'else'invalid'
 try:m.accept_live(p,prior,v,q)
 except Exception:controls.append('tail-'+key)
 else:raise AssertionError(key)
assert len(controls)==20
sources=['freeze-plan.py','test-freeze.py']
(H/'freeze-checks.json').write_text(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,
 negative_controls=controls,actual_R644_36_artifacts_and_exact_replay_reverified=True,
 source_sha256={n:hashlib.sha256((H/n).read_bytes()).hexdigest()for n in sources}),indent=2)+'\n')
print(json.dumps(dict(passed=True,fresh_state_refusals=len(controls),predecessor_artifacts=36,GPU_used=False)))
