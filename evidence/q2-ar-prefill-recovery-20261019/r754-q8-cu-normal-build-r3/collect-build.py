# SPDX-License-Identifier: MIT
"""Collect every closed GPU-masked diagnostic build artifact; no GPU execution."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

H = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


assert (H / 'actual-masked-build-driver-result.json').exists(), 'Keeper has not terminated'
p = read(H / 'masked-build-plan.json')
want = (H / 'masked-build-plan.sha256').read_text().strip()
assert sha(H / 'masked-build-plan.json') == want
ssh = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
       '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157']
remote = r'''import json,os,signal,subprocess,sys,time
from pathlib import Path
p=PLAN
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
assert json.loads((root/'release.json').read_bytes())['future_grant']is False
assert not list(Path('/sys/class/kfd/kfd/proc').iterdir())
paths=[t for d in Path('/sys/class/hwmon').glob('hwmon*') if (d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]
assert paths
peak=0
def sample():
 global peak
 values=[int(t.read_text()) for t in paths]
 assert values and all(-20000<t<100000 for t in values),'CPU thermal bound'
 peak=max(peak,*values)
sample();start=time.monotonic()
argv=['nice','-n','10','tar','-I','/usr/bin/zstd -q -T1 -3 --long=27','-cf','-','-C',str(root.parent),p['label']]
env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
child=subprocess.Popen(argv,stdout=sys.stdout.buffer,stderr=subprocess.PIPE,start_new_session=True,env=env)
error=None
try:
 while child.poll()is None:
  sample()
  if time.monotonic()-start>900:raise TimeoutError('Archive transport deadline')
  time.sleep(.5)
except BaseException as exc:error=repr(exc)
finally:
 if child.poll()is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 _,stderr=child.communicate()
 print(json.dumps(dict(actual_exit_code=child.returncode,error=error,elapsed_s=time.monotonic()-start,CPU_peak_mC=peak,GPU_used=False,stderr=stderr.decode(errors='replace'))),file=sys.stderr)
sys.exit(1 if error else child.returncode)
'''.replace('PLAN', repr(p))
with (H / 'collected.tar.zst').open('xb') as output:
    status = subprocess.run(ssh + ['python3 -B -'], input=remote.encode(),
                            stdout=output, stderr=subprocess.PIPE, timeout=950)
(H / 'collection-transport.stderr').write_bytes(status.stderr)
(H / 'collection-transport-exit.json').write_text(json.dumps(dict(actual_exit_code=status.returncode)) + '\n')
assert status.returncode == 0, status.stderr.decode(errors='replace')
decoder = subprocess.Popen(['/usr/bin/zstd', '-q', '-d', '-c', str(H / 'collected.tar.zst')],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
try:
    with tarfile.open(fileobj=decoder.stdout, mode='r|') as archive:
        for member in archive:
            assert member.name == p['label'] or member.name.startswith(p['label'] + '/')
            assert '..' not in Path(member.name).parts and not member.issym() and not member.islnk()
            archive.extract(member, H, filter='data')
    while decoder.stdout.read(1024 * 1024):
        pass
    decoder.stdout.close()
    error = decoder.stderr.read()
    assert decoder.wait() == 0, error
finally:
    if decoder.poll() is None:
        decoder.terminate()
        decoder.wait(timeout=10)
root = H / p['label']
strong, release = read(root / 'strong-closure.json'), read(root / 'release.json')
assert sha(root / 'plan.json') == want == strong['plan_sha256'] == release['plan_sha256']
assert release['strong_closure_sha256'] == sha(root / 'strong-closure.json')
for name, digest in strong['artifact_hashes'].items():
    assert sha(root / name) == digest, name
external = subprocess.run(ssh + ['python3 -B - ' + want], input=(H / 'external-build-check.py').read_bytes(),
                          capture_output=True, timeout=45)
(H / 'external-check.json').write_bytes(external.stdout)
(H / 'external-check.stderr').write_bytes(external.stderr)
(H / 'external-check-exit.json').write_text(json.dumps(dict(actual_exit_code=external.returncode)) + '\n')
assert external.returncode == 0 and json.loads(external.stdout)['passed']
review = read(root / 'independent-review.json') if (root / 'independent-review.json').exists() else dict(passed=False)
driver = read(H / 'actual-masked-build-driver-result.json')
result = dict(passed=strong['passed'] and release['passed'] and review['passed']
              and driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None,
              artifact_hashes_verified=len(strong['artifact_hashes']), full_build_outputs_collected=True,
              GPU_masked=True, strong_sha256=sha(root / 'strong-closure.json'),
              release_sha256=sha(root / 'release.json'), external_passed=True,
              model_inference=False, quality_assessed=False, future_grant=False,
              archive_sha256=sha(H / 'collected.tar.zst'), archive_bytes=(H / 'collected.tar.zst').stat().st_size)
(H / 'verification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
raise SystemExit(0 if result['passed'] else 1)
