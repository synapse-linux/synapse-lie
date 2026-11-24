# SPDX-License-Identifier: MIT
"""Check fresh-state rejection on CPU and the generic closed-model receipt reader."""
import copy,hashlib,importlib.util,json,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];O=H.parent/'r715-attention-qk-tagged-model256k'
read=lambda p:json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('hcu_fresh_gate',H/'freeze-plan.py');f=importlib.util.module_from_spec(spec);spec.loader.exec_module(f)
p=f.local_ready();prior,verified=f.closed_predecessor(O,read(O/'window-plan.json')['label'])
external=read(O/'external-check.json');live=dict(boot_id=p['boot_id'],KFD=[],tail=copy.deepcopy(external['registry_tail']),
 strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],model_stat=p['model_assets']['qwen']['stat'],
 memory_available_kib=p['min_memory_available_kib']+1,disk_free_bytes=p['min_disk_free_bytes']+1,CPU_mC=[50000],installed_files=p['installed_files'],registry_sha256='a'*64)
f.accept_live(p,prior,verified,live);refused=[]
def reject(name,call):
 try:call()
 except(AssertionError,KeyError,ValueError,FileNotFoundError):refused.append(name)
 else:raise AssertionError('Invalid state accepted: '+name)
for field,value in [('boot_id','other'),('KFD',[123]),('strong_sha256','0'*64),('release_sha256','0'*64),('model_stat',{}),
 ('memory_available_kib',0),('memory_available_kib',True),('disk_free_bytes',0),('disk_free_bytes',True),('CPU_mC',[]),('CPU_mC',[100001]),('CPU_mC',[True]),
 ('CPU_mC',[-20001]),('installed_files',[]),('registry_sha256',''),('registry_sha256','a'*63),('registry_sha256','Z'*64),('registry_sha256',True)]:
 q=copy.deepcopy(live);q[field]=value;reject(field+'-'+repr(value),lambda:f.accept_live(p,prior,verified,q))
for field,value in [('event','window_admit'),('label','other'),('boot_id','other'),('future_grant',True),('receipt','/tmp/other'),('receipt_sha256','0'*64),('strong_closure_sha256','0'*64)]:
 q=copy.deepcopy(live);q['tail'][field]=value;reject('tail-'+field,lambda:f.accept_live(p,prior,verified,q))
reject('wrong-closed-run-label',lambda:f.closed_predecessor(O,'wrong'))
with tempfile.TemporaryDirectory(prefix='lie-hcu-unclosed-')as temporary:
 root=Path(temporary)
 for name in ['window-plan.json','window-plan.sha256']:(root/name).write_bytes((O/name).read_bytes())
 reject('no-terminal-driver',lambda:f.closed_predecessor(root,prior['label']))
 (root/'actual-window-driver-result.json').write_text(json.dumps(dict(actual_child_exit_code=1,timeout=False,error=None)))
 reject('terminal-failed-driver',lambda:f.closed_predecessor(root,prior['label']))
result=dict(passed=True,CPU_only=True,GPU_used=False,remote_queries=0,new_admission=False,refused_mutations=refused,
 actual_closed_reference=prior['label'],actual_closed_reference_artifacts_verified=verified['artifact_hashes_verified'],incomplete_predecessor_refused_before_network=True,
 source_sha256={n:sha(H/n)for n in ['freeze-plan.py','test-freeze.py']})
(H/'fresh-state-checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,CPU_only=True,refused_states=len(refused),closed_reference_hashes=verified['artifact_hashes_verified'],GPU_used=False)))
