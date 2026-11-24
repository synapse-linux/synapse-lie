# SPDX-License-Identifier: MIT
"""Read-only recovery of the unadmitted preflight failure; never infer a release."""
import hashlib,json,shlex,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent
p=json.loads((H/'window-plan.json').read_text());sha=lambda b:hashlib.sha256(b).hexdigest()
remote='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label']
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157']
with(H/'failure-metadata.tar.gz').open('xb')as f:
 subprocess.run(ssh+[shlex.join(['tar','-czf','-','--exclude=fixture','--exclude=fixture2','--exclude=*.hsaco','-C',str(Path(remote).parent),p['label']])],stdout=f,check=True,timeout=60)
with tarfile.open(H/'failure-metadata.tar.gz')as a:a.extractall(H,filter='data')
root=H/p['label'];strong=json.loads((root/'strong-closure.json').read_text())
assert strong['passed']is False and strong['commands']==[]and strong['owned_identities']==[]
assert strong['error']=="FileNotFoundError(2, 'No such file or directory')"
assert not(root/'admission.json').exists()and not(root/'release.json').exists()
assert(root/'fixture-preflight.log').exists()and(root/'fixture2-preflight.log').exists()
for name in ['fixture','fixture2']:assert json.loads((root/(name+'-preflight.log')).read_text())['synthetic']
code='''import hashlib,json,time
from pathlib import Path
p=json.loads(PLAN);r=Path(ROOT);scans=[]
for _ in range(2):
 owned=[]
 for d in Path('/proc').iterdir():
  if not d.name.isdecimal():continue
  try:
   if HASH.encode() in (d/'cmdline').read_bytes():owned.append(d.name)
  except(FileNotFoundError,PermissionError,ProcessLookupError):pass
 scans.append(dict(kfd=[x.name for x in Path('/sys/class/kfd/kfd/proc').iterdir()],own_plan_processes=owned));time.sleep(.1)
raw=Path(p['registry_path']).read_bytes();v=Path(p['model_path']).stat()
actual=dict(device=v.st_dev,inode=v.st_ino,bytes=v.st_size,mtime_ns=v.st_mtime_ns,ctime_ns=v.st_ctime_ns)
out=dict(passed=all(not x['kfd']and not x['own_plan_processes']for x in scans)and hashlib.sha256(raw).hexdigest()==p['previous_registry_sha256']and actual==p['model_assets']['qwen']['stat']and not(r/'admission.json').exists()and not(r/'release.json').exists(),scans=scans,registry_sha256=hashlib.sha256(raw).hexdigest(),registry_unchanged=True,model_metadata_unchanged=actual==p['model_assets']['qwen']['stat'],strong_sha256=hashlib.sha256((r/'strong-closure.json').read_bytes()).hexdigest(),admitted=False,release_created=False,GPU_commands=0,future_grant=False)
print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
'''.replace('PLAN',repr(json.dumps(p))).replace('ROOT',repr(remote)).replace('HASH',repr(sha((H/'window-plan.json').read_bytes())))
(H/'failure-external-source.py').write_text(code)
run=subprocess.run(ssh+['python3 -B -'],input=code.encode(),capture_output=True,timeout=40)
(H/'failure-external-check.json').write_bytes(run.stdout);(H/'failure-external-check.stderr').write_bytes(run.stderr)
assert run.returncode==0,run.stderr
v=json.loads(run.stdout);assert v['passed']and v['strong_sha256']==sha((root/'strong-closure.json').read_bytes())
out=dict(passed=True,actual_driver_exit=1,unadmitted_preflight_failure_preserved=True,GPU_commands=0,
 staged_files_before_admission=True,failure='stale third preflight filename',
 strong_sha256=v['strong_sha256'],registry_unchanged=True,external_two_scans_passed=True,
 no_release_claimed=True,future_grant=False)
(H/'failure-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
