#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Collect only this closed diagnostic; verify every saved artifact."""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import tarfile
import time

h=Path(__file__).resolve().parent
root=h.parents[2]
p=json.loads((h/'window-plan.json').read_text())
ssh=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
     '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157']
# Post-retirement transport only. The frozen benchmark/reviewer are unchanged.
assert (h / 'actual-window-driver-result.json').exists(), 'keeper has not terminated'
started = time.monotonic()
remote = r"""from pathlib import Path
import json,os,signal,subprocess,sys,time
p=PLAN; root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
release=json.loads((root/'release.json').read_text())
assert release['future_grant'] is False
assert not list(Path('/sys/class/kfd/kfd/proc').iterdir())
sensors=[x for d in Path('/sys/class/hwmon').glob('hwmon*')
 if (d/'name').read_text().strip()=='k10temp' for x in d.glob('temp*_input')]
assert sensors
peak=0.0
def sample():
 global peak
 values=[int(n.read_text())/1000 for n in sensors]
 assert values and all(-40<v<100 for v in values), 'CPU thermal bound'
 peak=max(peak,*values)
sample(); begin=time.monotonic()
argv=['nice','-n','10','tar','-I','/usr/bin/zstd -q -T1 -3 --long=27','-cf','-',
 '--exclude=fixture','--exclude=qwen-control','--exclude=qwen-rebuilt','--exclude=qwen-candidate','-C',str(root.parent),p['label']]
env=dict(os.environ,ROCR_VISIBLE_DEVICES='-1',HIP_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
child=subprocess.Popen(argv,stdout=sys.stdout.buffer,stderr=subprocess.PIPE,start_new_session=True,env=env)
error=None
try:
 while child.poll() is None:
  sample()
  if time.monotonic()-begin>900: raise TimeoutError('bounded archive transfer')
  time.sleep(.5)
except BaseException as exc: error=repr(exc)
finally:
 if child.poll() is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 _,stderr=child.communicate()
 print(json.dumps(dict(collection_transport=True,actual_child_exit_code=child.returncode,error=error,
  elapsed_s=time.monotonic()-begin,maximum_CPU_C=peak,argv=argv,
  stderr=stderr.decode(errors='replace'),GPU_used=False)),file=sys.stderr,flush=True)
sys.exit(1 if error else child.returncode)
""".replace('PLAN',repr(p))
with (h / 'collected.tar.zst').open('xb') as output:
    transport = subprocess.run(ssh + ['python3 -B -'], input=remote.encode(),
                               stdout=output, stderr=subprocess.PIPE)
(h / 'collection-transport.stderr').write_bytes(transport.stderr)
assert transport.returncode == 0, transport.stderr.decode(errors='replace')
transferred = time.monotonic()
decoder = subprocess.Popen(['/usr/bin/zstd', '-q', '-d', '-c', str(h/'collected.tar.zst')],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
try:
    with tarfile.open(fileobj=decoder.stdout, mode='r|') as archive:
        for member in archive:
            assert member.name == p['label'] or member.name.startswith(p['label']+'/')
            assert '..' not in Path(member.name).parts and not member.issym() and not member.islnk()
            archive.extract(member, h, filter='data')
    while decoder.stdout.read(1024 * 1024):
        pass  # Consume tar padding before checking the decoder's actual exit.
    decoder.stdout.close()
    error = decoder.stderr.read()
    assert decoder.wait() == 0, error
finally:
    if decoder.poll() is None:
        decoder.terminate(); decoder.wait(timeout=10)
extracted = time.monotonic()
r=h/p['label']
def sha(f):
    with f.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()
strong=json.loads((r/'strong-closure.json').read_text())
for name,want in strong['artifact_hashes'].items():
    f=root/p['local_inputs'][name] if name in ('fixture','qwen-control','qwen-candidate') else r/name
    assert sha(f)==want,name
external=subprocess.run(ssh+['python3','-B','-',p['label'],(h/'window-plan.sha256').read_text().strip()],
    input=(h/'external-check.py').read_bytes(),capture_output=True)
(h/'external-check.json').write_bytes(external.stdout)
(h/'external-check.stderr').write_bytes(external.stderr)
assert external.returncode==0 and json.loads(external.stdout)['passed']
review=json.loads((r/'independent-review.json').read_text()) if (r/'independent-review.json').exists() else {'passed':False,'not_run_after_command_failure':True}
launch=json.loads((h/(p['label']+'-launch.json')).read_text())
out={'passed':strong['passed'] and review['passed'] and launch['actual_exit_code']==0,
     'artifact_hashes_verified':len(strong['artifact_hashes']),
     'strong_sha256':sha(r/'strong-closure.json'),
     'release_sha256':sha(r/'release.json'),'external_passed':True,
     'actual_launch_exit':launch['actual_exit_code'],'quality_assessed':False,'external_checker_sha256':sha(h/'external-check.py')}
out['collection_transport']=dict(codec='zstd3-long27-single-thread',archive_bytes=(h/'collected.tar.zst').stat().st_size,archive_sha256=sha(h/'collected.tar.zst'),transfer_seconds=transferred-started,extraction_seconds=extracted-transferred,verification_seconds=time.monotonic()-extracted,frozen_workload_changed=False)
(h/'verification.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))

raise SystemExit(0 if out["passed"] else 1)
