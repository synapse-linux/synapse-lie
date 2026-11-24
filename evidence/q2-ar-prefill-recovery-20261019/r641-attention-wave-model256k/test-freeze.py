# SPDX-License-Identifier: MIT
import copy,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('freeze',H/'freeze-plan.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
p=m.local_ready();prior,v=m.closed_predecessor(p)
live=dict(boot_id=p['boot_id'],kfd=[],tail=dict(boot_id=p['boot_id'],event='window_release',label=prior['label'],strong_closure_sha256=v['strong_sha256'],receipt_sha256=v['release_sha256'],receipt='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+prior['label']+'/release.json',future_grant=False),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],model_stat=p['model_assets']['qwen']['stat'],memory_available_kib=p['min_memory_available_kib']+1,disk_free_bytes=p['min_disk_free_bytes']+1,CPU_mC=[50000],profiler_sha256=p['profiler_sha256'],installed_files={x['path']:x['sha256']for x in p['installed_files']},storage=p['expected_source_storage'])
m.accept_live(p,prior,v,live);controls=[]
for k,val in [('boot_id','bad'),('kfd',[123]),('strong_sha256','0'*64),('release_sha256','0'*64),('model_stat',{}),('memory_available_kib',p['min_memory_available_kib']-1),('disk_free_bytes',p['min_disk_free_bytes']-1),('CPU_mC',[]),('CPU_mC',[100001]),('profiler_sha256','0'*64),('installed_files',{}),('storage',{})]:
 q=copy.deepcopy(live);q[k]=val
 try:m.accept_live(p,prior,v,q)
 except Exception:controls.append(k)
 else:raise AssertionError('Invalid live state accepted '+k)
for k,val in [('boot_id','bad'),('event','window_admit'),('label','old'),('receipt','wrong'),('future_grant',True),('strong_closure_sha256','0'*64),('receipt_sha256','0'*64)]:
 q=copy.deepcopy(live);q['tail'][k]=val
 try:m.accept_live(p,prior,v,q)
 except Exception:controls.append('tail-'+k)
 else:raise AssertionError('Invalid release state accepted '+k)
(H/'freeze-controls.json').write_text(json.dumps(dict(passed=True,GPU_used=False,actual_local_predecessor_verified=True,negative_controls=controls,source_sha256={name:m.sha(H/name)for name in ['freeze-plan.py','test-freeze.py']}),indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,negative_controls=len(controls))))
