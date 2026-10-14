# SPDX-License-Identifier: MIT
import datetime,fcntl,hashlib,json,os,re,struct,subprocess,sys
from pathlib import Path
r=Path.cwd();pp=r/'config/glm53-runtime-trace-155-r1-plan.json';p=json.loads(pp.read_text());d=r/'evidence/glm53-runtime-trace-155-r1-preparation'
sha=lambda q:hashlib.sha256(Path(q).read_bytes()).hexdigest()
v={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'plan_sha256':sha(pp),'GPU_run':False,'model_payload_access':False,'peer_confirmation_required':False}
rc=0
try:
 auth=json.loads((r/p['owner_authorization_path']).read_text());assert auth['host']==p['host'] and auth['peer_confirmation_required'] is False
 assert sha(r/p['owner_authorization_path'])==p['owner_authorization_sha256']
 assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot']
 f=subprocess.run(['findmnt','-n','-o','UUID','--target',p['epoch']],capture_output=True,text=True);assert f.returncode==0 and f.stdout.strip()==p['filesystem_UUID']
 v['global_kfd_clients']=sorted(os.listdir('/sys/class/kfd/kfd/proc'));assert not v['global_kfd_clients']
 v['MemAvailable_bytes']=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'));assert v['MemAvailable_bytes']>=p['minimum_available_memory_bytes']
 v['CPU_celsius']=[int(t.read_text())/1000 for h in Path('/sys/class/hwmon').glob('hwmon*') if (h/'name').read_text().strip()=='k10temp' for t in h.glob('temp*_input')]
 assert v['CPU_celsius'] and max(v['CPU_celsius'])<=p['cpu_limit_celsius']
 epoch=Path(p['epoch']);reg=epoch/'runs.jsonl';assert sha(reg)==p['previous_registry_sha256']
 last=json.loads(reg.read_text().splitlines()[-1]);assert last['event']=='release' and last['run_id']==p['previous_run_id']
 closure=json.loads((r/'evidence/glm53-full-shapes-functional-155-r2-preparation/enclosing-closure.json').read_text())
 def ident(pid):
  try:
   f=Path('/proc/'+str(pid)+'/stat').read_text().rsplit(')',1)[1].split()
   return {'pid':pid,'start':int(f[19]),'group':int(f[2])}
  except FileNotFoundError:return None
 for i in closure['recorded_identities_absent']:
  live=ident(i['pid']);assert live is None or live['start']!=i['start']
 assert not [i for h in Path('/proc').iterdir() if h.name.isdecimal() if (i:=ident(int(h.name))) and i['group'] in closure['owned_groups_absent']]
 fd=os.open(epoch/'gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
 try:
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);s=os.fstat(fd);assert {'device':s.st_dev,'inode':s.st_ino}==p['lease'];fcntl.flock(fd,fcntl.LOCK_UN)
 finally:os.close(fd)
 v['original_lease_free']=True
 prior=r/'evidence/glm53-optimized-model-functional-155-r1'
 strong=json.loads((prior/'strong-closure.json').read_text());assert strong['original_lease_free'] and strong['actual_gpu_exit_code']==0
 own=json.loads((prior/'admission.json').read_text())['supervisor']
 child=json.loads((prior/'child.json').read_text())
 for item in [own,child]:
  live=ident(item['pid']);assert live is None or live['start']!=item['start']
 assert not [i for h in Path('/proc').iterdir() if h.name.isdecimal() if (i:=ident(int(h.name))) and i['group']==child['group']]
 v['prior_model_supervisor_child_group_retired']=True
 for f,h in p['source'].items():assert sha(r/f)==h,f
 assert sha(r/p['command'][0])==p['executable_sha256'];v['source_files_verified']=len(p['source'])
 for name,expected in p['models'].items():
  stat=os.stat(name);actual={f:getattr(stat,f) for f in expected};assert actual==expected,name
 v['model_stats_match']=True
 ids=json.loads((r/'evidence/glm53-existing-bench-input-2048-r1/physical-ids.json').read_text())
 assert len(ids)==2048
 assert hashlib.sha256(struct.pack('<'+'i'*len(ids),*ids)).hexdigest()==p['contract']['physical_ids_LE_sha256']
 qualified=json.loads((r/'config/glm53-full-shapes-functional-qualification.json').read_text());assert qualified['actual_passed_stages']==16 and qualified['component_geometry_qualified']
 assert not (r/'evidence'/p['run_id']).exists()
 v['physical_prompt_tokens']=len(ids);v['all_checks_passed']=True
except BaseException as exc:rc=1;v['all_checks_passed']=False;v['error']=repr(exc)
v['actual_exit_code']=rc;v['finished']=datetime.datetime.now(datetime.timezone.utc).isoformat()
with (d/'global-preflight.json').open('x') as h:json.dump(v,h,indent=2);h.write('\n')
print(json.dumps(v));sys.exit(rc)
