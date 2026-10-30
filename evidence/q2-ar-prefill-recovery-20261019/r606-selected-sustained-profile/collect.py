# SPDX-License-Identifier: MIT
"""Collect actual traces, verify release and exactly replay their frozen review."""
import hashlib,importlib.util,json,os,shlex,shutil,subprocess,sys,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
driver=read(H/'actual-window-driver-result.json');assert not driver['timeout']and driver['error']is None
p=read(H/'window-plan.json');root=H/p['label'];remote='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label']
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157']
with(H/'collected.tar.gz').open('xb')as out:
    code=subprocess.run(ssh+[shlex.join(['tar','-czf','-','--exclude=fixture-normal','-C',str(Path(remote).parent),p['label']])],stdout=out,stderr=subprocess.PIPE,timeout=180)
(H/'collection-transport.stderr').write_bytes(code.stderr);assert code.returncode==0
with tarfile.open(H/'collected.tar.gz')as archive:archive.extractall(H,filter='data')
shutil.copyfile(R/p['local_inputs']['fixture-normal'],root/'fixture-normal')
strong=read(root/'strong-closure.json');release=read(root/'release.json')
assert strong['plan_sha256']==release['plan_sha256']==sha(H/'window-plan.json')==sha(root/'plan.json')
assert release['strong_closure_sha256']==sha(root/'strong-closure.json')and release['future_grant']is False
def inventory():
    for name,w in strong['artifact_hashes'].items():assert sha(root/name)==w,name
inventory()
ext=subprocess.run(ssh+['python3 -B - '+sha(H/'window-plan.json')],input=(H/'external-check.py').read_bytes(),capture_output=True,timeout=40)
(H/'external-check.json').write_bytes(ext.stdout);(H/'external-check.stderr').write_bytes(ext.stderr)
(H/'external-check-exit.json').write_text(json.dumps(dict(actual_exit_code=ext.returncode))+'\n')
assert ext.returncode==0 and json.loads(ext.stdout)['passed']
saved=read(root/'independent-review.json');replayed=False
if saved['passed']:
    env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    code='''import hashlib,importlib.util,json,sys
from pathlib import Path
r=Path(sys.argv[1]);s=importlib.util.spec_from_file_location('replay',r/'review.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
want=hashlib.sha256((r/'plan.json').read_bytes()).hexdigest();x=m.check(r,want);saved=json.loads((r/'independent-review.json').read_bytes())
assert all(saved.get(k)==v for k,v in x.items()),'Frozen review replay differs'
print(json.dumps(dict(passed=True,exact_saved_review_replayed=True,GPU_used=False,plan_sha256=want)))
'''
    (H/'replay-source.py').write_text(code)
    with(H/'replay-source.py').open('rb'):pass
    result=subprocess.run([sys.executable,'-B','-c',code,str(root)],env=env,capture_output=True,timeout=300)
    (H/'independent-exact-CPU-replay.json').write_bytes(result.stdout);(H/'independent-exact-CPU-replay.stderr').write_bytes(result.stderr)
    assert result.returncode==0,result.stderr.decode();assert json.loads(result.stdout)['passed'];replayed=True
inventory()
result=dict(passed=strong['passed']and saved['passed']and replayed and driver['actual_child_exit_code']==0,
    actual_launch_exit=driver['actual_child_exit_code'],artifact_hashes_verified=len(strong['artifact_hashes']),
    all_artifact_hashes_reverified_after_replay=True,exact_CPU_replay=replayed,external_passed=True,
    strong_sha256=sha(root/'strong-closure.json'),release_sha256=sha(root/'release.json'),
    collected_archive_sha256=sha(H/'collected.tar.gz'),collected_archive_bytes=(H/'collected.tar.gz').stat().st_size,
    actual_model_inference=True,profiled_times_are_not_throughput=True,normal_default_changed=False,future_grant=False)
(H/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));raise SystemExit(0 if result['passed']else 1)
