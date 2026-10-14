# SPDX-License-Identifier: MIT
import datetime,fcntl,hashlib,json,os,re,subprocess
from pathlib import Path
r=Path.cwd();d=r/'evidence/glm53-decode-index-r1-preparation'
H=lambda x:hashlib.sha256(Path(x).read_bytes()).hexdigest()
old=json.loads((r/'config/glm53-optimized-model-functional-155-r1-plan.json').read_text())
p={k:old[k] for k in ['schema','host','boot','filesystem_UUID','epoch','lease','cpu_limit_celsius','owner_authorization_path','owner_authorization_sha256','peer_notification_threads']}
p.update(created=datetime.datetime.now(datetime.timezone.utc).isoformat(),run_id='glm53-decode-index-functional-155-r1',checkpoint=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),working_candidate='original score body plus existing parallel selector only for decode',timeout_seconds=120,minimum_available_memory_bytes=1073741824,peer_confirmation_required=False,original_weight_access=False,bench=False,performance_qualification=False,models={},host_checks=[],goal_met=False)
p['command']=['.deps/glm53-mmq-candidate/test_glm53_dsa_gpu','--decode-index-only']
p['executable_sha256']=H(r/p['command'][0])
p['environment']={'LC_ALL':'C','TZ':'UTC','LIE_GLM53_FIXTURE_EVIDENCE':str(r/'evidence'/p['run_id'])}
p['scope']='New composed decode entry only: 14 synthetic original-versus-parallel GPU comparisons, all score/ID bytes, guards and read-only inputs. No old qualified mode, model access, performance trial, build or other host. Bound120s; collection/hash, original release and independent closure.'
p['contract']={'case_count':14,'frontiers_pattern0':[1,2048,2049,2051,2052,32772,65540,131076,1048576],'nonfinite_tie_patterns_at2052':[1,2,3,4,5],'original_score_arithmetic_unchanged':True,'original_scalar_control_retained':True,'full_output_bytes_required_equal':True,'original_model_context_fit_claim':False}
paths=[f for f in old['source'] if not f.startswith('.deps/glm53-lie-bench-core/') and not f.startswith('evidence/') and not f.endswith('qualification.json')]
paths+=['tests/glm53_decode_index_gpu.inc','evidence/glm53-decode-index-r1-preparation/build-commands.json','evidence/glm53-decode-index-r1-preparation/sanitized-ctest.json','evidence/glm53-decode-index-r1-preparation/artifacts-before.json','evidence/glm53-decode-index-r1-preparation/artifacts-after.json']
p['source']={f:H(r/f) for f in sorted(set(paths))}
assert H(r/p['owner_authorization_path'])==p['owner_authorization_sha256']
assert json.loads((r/p['owner_authorization_path']).read_text())['peer_confirmation_required'] is False
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot']
lines=Path('/proc/net/fib_trie').read_text().splitlines()
ips=sorted({re.search(r'(\d+\.\d+\.\d+\.\d+)',lines[i-1]).group(1) for i,l in enumerate(lines) if '/32 host LOCAL' in l})
assert p['host'] in ips
fs=subprocess.run(['findmnt','-n','-o','UUID','--target',p['epoch']],capture_output=True,text=True)
assert fs.returncode==0 and fs.stdout.strip()==p['filesystem_UUID']
assert not os.listdir('/sys/class/kfd/kfd/proc')
temps=[int(t.read_text())/1000 for h in Path('/sys/class/hwmon').glob('hwmon*') if (h/'name').read_text().strip()=='k10temp' for t in h.glob('temp*_input')]
assert temps and max(temps)<=p['cpu_limit_celsius']
mem=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'))
assert mem>=p['minimum_available_memory_bytes']
epoch=Path(p['epoch']);reg=epoch/'runs.jsonl'
last=json.loads(reg.read_text().splitlines()[-1]);assert last['event']=='release' and last['run_id']=='glm53-runtime-trace-155-r1'
p['previous_run_id']=last['run_id'];p['previous_registry_sha256']=H(reg)
def ident(pid):
 try:
  s=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split();return dict(pid=pid,start=int(s[19]),group=int(s[2]))
 except FileNotFoundError:return None
prior=r/'evidence'/last['run_id']
strong=json.loads((prior/'strong-closure.json').read_text());assert strong['original_lease_free'] and strong['artifacts_verified']
supervisor=json.loads((prior/'admission.json').read_text())['supervisor'];child=json.loads((prior/'child.json').read_text())
for i in [supervisor,child]:
 live=ident(i['pid']);assert live is None or live['start']!=i['start']
assert not [i for a in Path('/proc').iterdir() if a.name.isdecimal() if (i:=ident(int(a.name))) and i['group']==child['group']]
fd=os.open(epoch/'gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
try:
 fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);s=os.fstat(fd);assert {'device':s.st_dev,'inode':s.st_ino}==p['lease'];fcntl.flock(fd,fcntl.LOCK_UN)
finally:os.close(fd)
v={'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'local_IPs':ips,'boot':p['boot'],'filesystem_UUID':p['filesystem_UUID'],'global_KFD':[],'CPU_celsius':temps,'MemAvailable_bytes':mem,'original_lease_free':True,'prior_supervisor_child_group_retired':True,'registry_sha256':H(reg),'source_files_verified':len(p['source']),'actual_exit_code':0,'GPU_started':False,'peer_confirmation_required':False}
with (d/'global-preflight.json').open('x') as f:json.dump(v,f,indent=2);f.write('\n')
p['source'][str((d/'global-preflight.json').relative_to(r))]=H(d/'global-preflight.json')
pp=r/'config/glm53-decode-index-functional-155-r1-plan.json'
with pp.open('x') as f:json.dump(p,f,indent=2);f.write('\n')
print(json.dumps({'plan':str(pp.relative_to(r)),'sha256':H(pp),'executable_sha256':p['executable_sha256'],'source_files':len(p['source']),'actual_exit_code':0,'preflight':v}))

