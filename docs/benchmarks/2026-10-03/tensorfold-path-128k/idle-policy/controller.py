#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Owner-directed idle reference policy: stop pinned TensorFold, never restart."""
from pathlib import Path
import fcntl,hashlib,importlib.util,json,os,subprocess,time,urllib.request
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
cap=root/'capsules/a8b94a2ec7105a01'
out=root/'evidence/tensorfold-reference-idle-r1'
out.mkdir(exist_ok=False)
spec=importlib.util.spec_from_file_location('idle_observer',cap/'tools/spark-run.py')
observer=importlib.util.module_from_spec(spec);spec.loader.exec_module(observer)
record={'started_ns':time.time_ns(),'controller':observer.identity(os.getpid()),'errors':[],
        'authorization':'Owner directs keeping TensorFold stopped between experiments; start only when required for tests',
        'reference_policy':'test-only-no-automatic-restart','exit_code':125}
lease=os.open(root/'coordination/gpu.lock',os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW)
def save(name,value):
 (out/name).write_text(json.dumps(value,indent=2)+'\n')
try:
 fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
 record['lease']=observer.check_lease(lease,root/'coordination/gpu.lock')
 assert (record['lease']['device'],record['lease']['inode'])==(66306,35395086)
 observer.REFERENCE=observer.reference_processes()
 before=json.loads(observer.query(['docker','inspect',observer.REFERENCE_CONTAINER]))[0]
 save('reference-before.json',before)
 record['reference_before']=observer.identity(before['State']['Pid']) if before['State']['Running'] else None
 if before['State']['Running']:
  with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=5) as stream: health=json.load(stream)
  assert health.get('ok') and not health.get('busy') and health.get('requests_running')==0,health
  save('health-before.json',health)
  with (out/'observations-before.jsonl').open('x') as log:observer.sample(log,observer.sensors())
  argv=['docker','stop','--time','120',observer.REFERENCE_CONTAINER]
  result=subprocess.run(argv,capture_output=True,text=True,timeout=150)
  save('stop.json',{'argv':argv,'exit_code':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
  result.check_returncode()
 after=json.loads(observer.query(['docker','inspect',observer.REFERENCE_CONTAINER]))[0]
 save('reference-after.json',after)
 assert not after['State']['Running'] and after['State']['Pid']==0
 for field in ['Config','HostConfig','Image','Id']:assert before[field]==after[field],field
 canonical=lambda values:sorted(json.dumps(x,sort_keys=True,separators=(',',':')) for x in values)
 assert canonical(before['Mounts'])==canonical(after['Mounts'])
 record['reference_configuration_preserved']=True
 item=record['reference_before']
 now=observer.identity(item['pid']) if item else None
 assert not item or not now or now['start_ticks']!=item['start_ticks']
 record['prior_reference_identity_absent']=True
 observer.REFERENCE=observer.reference_processes();assert observer.REFERENCE=={}
 with (out/'observations-after.jsonl').open('x') as log:
  observation=observer.sample(log,observer.sensors(),exclusive_model=True)
 assert not observation['clients']
 record.update(reference_running=False,gpu_free=True,exit_code=0)
except BaseException as exc:
 record['errors'].append({'type':type(exc).__name__,'message':str(exc)})
finally:
 record['ended_ns']=time.time_ns();save('result.json',record);os.close(lease)
print(json.dumps(record),flush=True)
raise SystemExit(record['exit_code'])
