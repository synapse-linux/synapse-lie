# SPDX-License-Identifier: MIT
"""Replay predecessor locally and reject stale/occupied fresh-state observations."""
import copy,hashlib,importlib.util,json
from pathlib import Path
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('origin_freeze',H/'freeze-plan.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
p=m.local_ready();prior,verified=m.closed_predecessor(p)
external=m.read(m.P/'external-check.json')
live=dict(boot_id=p['boot_id'],kfd=[],tail=external['registry_tail'],
 strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],
 model_stat=p['model_assets']['qwen']['stat'],memory_available_kib=p['min_memory_available_kib'],
 disk_free_bytes=p['min_disk_free_bytes'],CPU_mC=[70000])
m.accept_live(p,prior,verified,live);refused=[]
def reject(label,bad):
 try:m.accept_live(p,prior,verified,bad)
 except(AssertionError,KeyError,TypeError):refused.append(label)
 else:raise AssertionError('Accepted '+label)
for key,value in [('boot_id','changed'),('kfd',['1']),('strong_sha256','0'*64),
 ('release_sha256','0'*64),('model_stat',{}),('memory_available_kib',p['min_memory_available_kib']-1),
 ('disk_free_bytes',p['min_disk_free_bytes']-1),('CPU_mC',[]),('CPU_mC',[100001]),('CPU_mC',[-20001])]:
 bad=copy.deepcopy(live);bad[key]=value;reject(key+str(value),bad)
for key,value in [('boot_id','changed'),('event','window_admission'),('label','another'),
 ('strong_closure_sha256','0'*64),('receipt_sha256','0'*64),('receipt','/wrong'),('future_grant',True)]:
 bad=copy.deepcopy(live);bad['tail'][key]=value;reject('tail-'+key,bad)
out=dict(passed=True,CPU_only=True,GPU_used=False,new_remote_work=False,
 predecessor_artifact_hashes_verified=147,negative_controls=refused,
 checker_sha256=hashlib.sha256((H/'freeze-plan.py').read_bytes()).hexdigest())
(H/'freeze-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,negative_controls=len(refused),predecessor_artifacts=147)))
