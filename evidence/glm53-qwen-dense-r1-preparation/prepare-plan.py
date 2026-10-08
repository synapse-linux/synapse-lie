# SPDX-License-Identifier: MIT
# Retained executed evidence command; frozen destinations intentionally refuse overwrite.
import datetime,fcntl,hashlib,json,os,re,subprocess,tarfile
from pathlib import Path
r=Path.cwd();d=r/'evidence/glm53-qwen-dense-r1-preparation'
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=json.loads((r/'config/glm53-qwen-routed-functional-155-r3-plan.json').read_text())
p={k:old[k] for k in ['schema','host','boot','filesystem_UUID','epoch','lease','cpu_limit_celsius','owner_authorization_path','owner_authorization_sha256','peer_notification_threads']}
p.update(created=datetime.datetime.now(datetime.timezone.utc).isoformat(),run_id='glm53-qwen-dense-functional-155-r1',checkpoint=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),working_candidate='Original Qwen dense Q8 F16/I8 shape dispatch, K128 support and one prepared input per same-shape pair in existing C17 prefill',timeout_seconds=300,minimum_available_memory_bytes=8589934592,peer_confirmation_required=False,original_weight_access=False,bench=False,performance_qualification=False,models={},goal_met=False)
p['command']=['.deps/glm53-mmq-candidate/test_glm53_numeric_gpu','--dense-wmma-only']
p['executable_sha256']=H(r/p['command'][0])
p['environment']={'LC_ALL':'C','TZ':'UTC'}
p['scope']='Eight new-only dense Q8 WMMA cases, including original GLM4096/4096,128/8192,1536/16384 at2048 tokens. Full grouped versus single GPU bytes, independent activation packing and FP64 small/full-large/sampled dots, finite outputs, guards, late-descriptor and active-map refusals. Original threshold unchanged; report all deviations and exit1 if any. No original model, benchmark, other host or replay of qualified controls. Bound300s CPU98; full closure and notifications.'
p['contract']={'cases':8,'legacy_FP64_absolute':0.00008,'legacy_FP64_relative':0.00005,'numerical_failure_exit':1,'group_single_GPU_full_byte_comparison':True,'stored_Q8_unchanged':True,'F16_or_I8_activation_arithmetic_changed':True,'decode_unchanged':True,'model_quality_or_performance':False}
p['host_checks']=['evidence/glm53-qwen-dense-r1-preparation/'+n+'.json' for n in ['source-verification','build-release-r1','build-numeric-r2','release-ctest','build-sanitized','sanitized-ctest']]
paths=[f for f in old['source'] if not f.startswith('evidence/')]
paths += [str(f.relative_to(r)) for f in (r/'src/models/glm53').glob('*') if f.is_file()]
paths += [str(f.relative_to(r)) for f in (r/'.deps/glm53-qwen-dense-kernels-v1').glob('*') if f.is_file()]
paths += ['tests/glm53_dense_gpu.inc','tests/glm53_routed_gpu.inc','config/glm53-qwen-dense-port.json','tools/prepare-glm53-qwen-dense.py','cmake/glm53/CMakeLists.txt']+p['host_checks']
p['source']={f:H(r/f) for f in sorted(set(paths))}
for f in p['host_checks']:assert json.loads((r/f).read_text())['exit_code']==0
assert H(r/p['owner_authorization_path'])==p['owner_authorization_sha256']
assert json.loads((r/p['owner_authorization_path']).read_text())['peer_confirmation_required'] is False
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot']
lines=Path('/proc/net/fib_trie').read_text().splitlines()
ips=sorted({re.search(r'(\d+\.\d+\.\d+\.\d+)',lines[i-1]).group(1) for i,l in enumerate(lines) if '/32 host LOCAL' in l});assert p['host'] in ips
fs=subprocess.run(['findmnt','-n','-o','UUID','--target',p['epoch']],capture_output=True,text=True);assert fs.returncode==0 and fs.stdout.strip()==p['filesystem_UUID']
assert not os.listdir('/sys/class/kfd/kfd/proc')
temps=[int(t.read_text())/1000 for h in Path('/sys/class/hwmon').glob('hwmon*') if (h/'name').read_text().strip()=='k10temp' for t in h.glob('temp*_input')]
assert temps and max(temps)<=p['cpu_limit_celsius']
mem=next(int(s.split()[1])*1024 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:'));assert mem>=p['minimum_available_memory_bytes']
epoch=Path(p['epoch']);reg=epoch/'runs.jsonl';last=json.loads(reg.read_text().splitlines()[-1]);assert last['event']=='release' and last['run_id']=='glm53-qwen-routed-model-155-r1'
p['previous_run_id']=last['run_id'];p['previous_registry_sha256']=H(reg)
def ident(pid):
 try:
  s=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split();return dict(pid=pid,start=int(s[19]),group=int(s[2]))
 except FileNotFoundError:return None
prior=r/'evidence'/last['run_id'];strong=json.loads((prior/'strong-closure.json').read_text());assert strong['original_lease_free'] and strong['artifacts_verified']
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
pp=r/'config/glm53-qwen-dense-functional-155-r1-plan.json'
with pp.open('x') as f:json.dump(p,f,indent=2);f.write('\n')
with tarfile.open(d/'candidate-source.tar.gz','w:gz') as tar:
 for name in p['source']:tar.add(r/name,arcname=name,recursive=False)
with tarfile.open(d/'candidate-source.tar.gz','r:gz') as tar:
 for name,h in p['source'].items():assert hashlib.sha256(tar.extractfile(name).read()).hexdigest()==h
print(json.dumps({'plan':str(pp.relative_to(r)),'sha256':H(pp),'source_files':len(p['source']),'executable_sha256':p['executable_sha256'],'preflight':v}))
