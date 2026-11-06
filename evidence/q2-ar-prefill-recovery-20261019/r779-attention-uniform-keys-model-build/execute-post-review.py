# SPDX-License-Identifier: MIT
"""Read-only, masked post-release artifact audit; preserve every frozen failure."""
import copy,hashlib,importlib.util,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
p=read(H/'masked-build-plan.json');v=read(H/'verification.json');root=H/p['label']
assert not v['passed'] and v['external_passed']and read(H/'external-check.json')['passed']
assert read(root/'build-case-result.json')['actual_exit_code']==0
assert read(root/'independent-review.json')['error']=="KeyError('commands')"
spec=importlib.util.spec_from_file_location('corrected_commands_reader',H/'post-release-review.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
rows=read(root/'workspace/commands.json');assert m.check_commands(rows)
controls=[]
for name in ('missing','duplicate','failed','wrong-label','bool-exit','str-exit'):
 bad=copy.deepcopy(rows)
 if name=='missing':bad.pop()
 elif name=='duplicate':bad.append(copy.deepcopy(bad[0]))
 elif name=='failed':bad[0]['actual_exit_code']=1
 elif name=='wrong-label':bad[0]['label']='wrong'
 elif name=='bool-exit':bad[0]['actual_exit_code']=False
 else:bad[0]['actual_exit_code']='0'
 try:m.check_commands(bad)
 except AssertionError:controls.append(name)
 else:raise AssertionError('Bad command record accepted')
(H/'post-review-command-controls.json').write_text(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,negative_controls=controls),indent=2)+'\n')
source=(H/'post-release-review.py').read_text()
code='''import hashlib,json,os,signal,sys,time,types
from pathlib import Path
os.environ.update(HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');os.nice(10)
p=PLAN
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_bytes())
s=read(root/'strong-closure.json');release=read(root/'release.json')
assert not s['passed']and not release['passed']and release['future_grant']is False
assert s['commands']==[dict(role='build',actual_exit_code=0),dict(role='review',actual_exit_code=1)]
assert sha(root/'strong-closure.json')==STRONG and sha(root/'release.json')==RELEASE
registry=sha(p['registry_path']);started=time.monotonic()
peak=0
def guard(*args):
 global peak
 assert time.monotonic()-started<300
 assert not list(Path('/sys/class/kfd/kfd/proc').iterdir())
 assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
 for hw in Path('/sys/class/hwmon').glob('hwmon*'):
  if (hw/'name').exists()and(hw/'name').read_text().strip()=='k10temp':
   for f in hw.glob('temp*_input'):
    t=int(f.read_text());assert -20000<t<=100000;peak=max(peak,t)
guard();signal.signal(signal.SIGALRM,guard);signal.setitimer(signal.ITIMER_REAL,1,1)
for n,want in s['artifact_hashes'].items():assert sha(root/n)==want,n
out=root.parent/(p['label']+'-post-review-r2');out.mkdir(exist_ok=False)
m=types.ModuleType('independent_corrected_review');m.__dict__['audit_output']=out
exec(compile(SOURCE,'pinned-post-release-review','exec'),m.__dict__)
result=m.check(root)
for n,want in s['artifact_hashes'].items():assert sha(root/n)==want,n
assert sha(p['registry_path'])==registry
for role,asset in p['model_assets'].items():
 assert asset['exists']is True
 t=Path(asset['path']).stat();actual=dict(device=t.st_dev,inode=t.st_ino,bytes=t.st_size,mtime_ns=t.st_mtime_ns,ctime_ns=t.st_ctime_ns);assert actual==asset['stat'],role
signal.setitimer(signal.ITIMER_REAL,0);guard()
result.update(original_frozen_build_gate_passed=False,original_review_failure_preserved=True,
 actual_compile_link_commands_exit0=True,artifact_hashes_verified=len(s['artifact_hashes']),
 artifact_hashes_reverified_after_review=True,corrected_source_sha256=SOURCE_SHA,
 build_receipt_sha256=sha(root/'workspace/build-receipt.json'),original_strong_sha256=STRONG,original_release_sha256=RELEASE,
 source_or_binary_changed_for_review=False,CPU_peak_mc=peak,registry_unchanged=True,KFD_empty=True,
 model_metadata_unchanged=True,normal_default_changed=False,future_grant=False)
(out/'result.json').write_text(json.dumps(result,indent=2)+'\\n')
print(json.dumps(result))
'''.replace('PLAN',repr(p)).replace('STRONG',repr(v['strong_sha256'])).replace('RELEASE',repr(v['release_sha256'])).replace('SOURCE_SHA',repr(sha(H/'post-release-review.py'))).replace('SOURCE',repr(source))
(H/'post-review-remote-source.py').write_text(code)
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -']
q=subprocess.run(ssh,input=code.encode(),capture_output=True,timeout=330)
(H/'post-release-static-review.json').write_bytes(q.stdout);(H/'post-release-static-review.stderr').write_bytes(q.stderr)
(H/'post-release-static-review-exit.json').write_text(json.dumps(dict(actual_exit_code=q.returncode))+'\n')
assert q.returncode==0,q.stderr.decode(errors='replace')
r=json.loads(q.stdout);assert r['passed']and not r['original_frozen_build_gate_passed']and r['original_review_failure_preserved']
print(json.dumps(dict(passed=True,actual_CTests=r['actual_CTests'],original_review_failure_preserved=True,numerical_recompiled=False,GPU_used=False)))
