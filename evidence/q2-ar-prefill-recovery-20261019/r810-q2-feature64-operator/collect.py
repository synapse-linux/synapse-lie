# SPDX-License-Identifier: MIT
"""Collect a retired Q8 operator and complete arrays; never starts a workload."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

H = Path(__file__).resolve().parent
LIMITS = dict(per_file_bytes=8 * 1024**3, uncompressed_bytes=10 * 1024**3)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def extract_module():
    spec = importlib.util.spec_from_file_location('safe_extraction', H / 'safe-extraction.py')
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def main():
    assert (H / 'actual-window-driver-result.json').exists(), 'Keeper has not terminated; no evidence transfer'
    plan = read(H / 'window-plan.json');want = sha(H / 'window-plan.json')
    assert want == (H / 'window-plan.sha256').read_text().strip()
    assert not (H / plan['label']).exists(), 'Refuse to overwrite a collected scope'
    assert shutil.disk_usage(H).free >= 2 * LIMITS['uncompressed_bytes'] + 64 * 1024**2
    remote = r'''import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
p=PLAN;want=WANT;limits=LIMITS
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
assert sha(root/'plan.json')==want
release=json.loads((root/'release.json').read_bytes());strong=json.loads((root/'strong-closure.json').read_bytes())
assert release['future_grant']is False and release['plan_sha256']==strong['plan_sha256']==want
assert release['strong_closure_sha256']==sha(root/'strong-closure.json')
admission=json.loads((root/'admission.json').read_bytes())
proc=Path('/proc',str(admission['supervisor_pid']),'stat')
if proc.exists():
 fields=proc.read_text().rsplit(') ',1)[1].split()
 assert fields[0]in ('Z','X')or int(fields[19])!=admission['supervisor_start_ticks'],'Keeper still live'
assert not list(Path('/sys/class/kfd/kfd/proc').iterdir())
tail=json.loads(Path(p['registry_path']).read_bytes().splitlines()[-1])
assert tail['event']=='window_release'and tail['label']==p['label']and tail['receipt_sha256']==sha(root/'release.json')
files=[f for f in root.rglob('*')if f.is_file()]
assert all(not f.is_symlink()and f.stat().st_size<=limits['per_file_bytes']for f in files)
assert sum(f.stat().st_size for f in files)<=limits['uncompressed_bytes']
sensors=[v for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').read_text().strip()=='k10temp'for v in d.glob('temp*_input')]
assert sensors
def thermal():assert all(-20000<int(v.read_text())<=100000 for v in sensors),'CPU thermal bound'
thermal();start=time.monotonic()
child=subprocess.Popen(['nice','-n','10','tar','-I','/usr/bin/zstd -q -T1 -3','-cf','-','-C',str(root.parent),p['label']],
 stdout=sys.stdout.buffer,stderr=subprocess.PIPE,start_new_session=True,
 env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1'))
error=None
try:
 while child.poll()is None:
  thermal();assert time.monotonic()-start<900,'Evidence transport timeout';time.sleep(.5)
except BaseException as exc:error=repr(exc)
finally:
 if child.poll()is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 _,stderr=child.communicate()
 print(json.dumps(dict(actual_exit_code=child.returncode,error=error,stderr=stderr.decode(errors='replace'),GPU_used=False)),file=sys.stderr)
raise SystemExit(1 if error else child.returncode)
'''.replace('PLAN', repr(plan)).replace('WANT', repr(want)).replace('LIMITS', repr(LIMITS))
    ssh = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
           '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157']
    archive = H / 'collected.tar.zst'
    with archive.open('xb') as out:
        result = subprocess.run(ssh + ['python3 -B -'], input=remote.encode(), stdout=out, stderr=subprocess.PIPE, timeout=950)
    (H / 'collection-transport.stderr').write_bytes(result.stderr)
    (H / 'collection-transport-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode)) + '\n')
    assert result.returncode == 0, result.stderr.decode(errors='replace')
    decoder = subprocess.Popen(['/usr/bin/zstd', '-q', '-d', '-c', str(archive)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        extraction = extract_module().extract_archive(decoder.stdout, H, plan['label'], LIMITS)
        while decoder.stdout.read(1024**2):pass
        decoder.stdout.close();error = decoder.stderr.read()
        assert decoder.wait(timeout=10) == 0, error
    finally:
        if decoder.poll() is None:decoder.terminate();decoder.wait(timeout=10)
    root = H / plan['label'];strong, release = read(root / 'strong-closure.json'), read(root / 'release.json')
    assert sha(root / 'plan.json') == strong['plan_sha256'] == release['plan_sha256'] == want
    assert release['strong_closure_sha256'] == sha(root / 'strong-closure.json')
    actual = {str(f.relative_to(root)) for f in root.rglob('*') if f.is_file()}
    assert actual == set(strong['artifact_hashes']) | {'strong-closure.json', 'release.json'}
    for name, digest in strong['artifact_hashes'].items():assert sha(root / name) == digest, name
    external = subprocess.run(ssh + ['python3 -B - ' + want], input=(H / 'external-check.py').read_bytes(), capture_output=True, timeout=45)
    (H / 'external-check.json').write_bytes(external.stdout)
    (H / 'external-check.stderr').write_bytes(external.stderr)
    (H / 'external-check-exit.json').write_text(json.dumps(dict(actual_exit_code=external.returncode)) + '\n')
    assert external.returncode == 0 and json.loads(external.stdout)['passed'] is True
    review = read(root / 'independent-review.json') if (root / 'independent-review.json').exists() else dict(passed=False)
    driver = read(H / 'actual-window-driver-result.json')
    report = dict(passed=strong['passed'] and release['passed'] and review['passed'] and
        driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None,
        complete_operator_outputs_collected=True, artifact_hashes_verified=len(strong['artifact_hashes']),
        strong_sha256=sha(root / 'strong-closure.json'), release_sha256=sha(root / 'release.json'), external_passed=True,
        archive_sha256=sha(archive), archive_bytes=archive.stat().st_size, extraction=extraction,
        GPU_masked=False, model_inference=False, actual_GPU_qualification=bool(strong['passed'] and review['passed']), operator_performance_assessed=bool(review.get('operator_performance_assessed',False)), future_grant=False)
    (H / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
