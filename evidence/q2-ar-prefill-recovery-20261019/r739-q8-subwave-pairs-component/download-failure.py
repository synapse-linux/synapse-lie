# SPDX-License-Identifier: MIT
"""Read only the hash-bound saved synthetic failure; no GPU or model access."""
import hashlib
import json
from pathlib import Path
import subprocess

home = Path(__file__).resolve().parent
plan = json.loads((home / 'window-plan.json').read_text())
run = home / plan['label']
strong = json.loads((run / 'strong-closure.json').read_text())
assert not strong['passed']
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(run / 'release.json') == json.loads((home / 'verification.json').read_text())['release_sha256']
expected = strong['artifact_hashes']['numerical/arrays.bin.gz']
remote = str(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / plan['label'])
code = '''import hashlib,json,os,sys
from pathlib import Path
root=Path(ROOT);p=PLAN
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
def sha(path):
 with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert sha(root/'release.json')==RELEASE
array=root/'numerical/arrays.bin.gz'
assert 0<array.stat().st_size<256*1024**2 and sha(array)==EXPECTED
for hw in Path('/sys/class/hwmon').glob('hwmon*'):
 if(hw/'name').exists()and(hw/'name').read_text().strip()=='k10temp':
  for sensor in hw.glob('temp*_input'):assert -20000<int(sensor.read_text())<=100000
with array.open('rb')as f:
 while data:=f.read(1024**2):sys.stdout.buffer.write(data)
sys.stdout.buffer.flush()
'''.replace('ROOT', repr(remote)).replace('PLAN', repr(plan)).replace('RELEASE', repr(sha(run / 'release.json'))).replace('EXPECTED', repr(expected))
destination = home / 'failed-arrays.bin.gz'
with destination.open('xb') as output:
    child = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o',
        'ConnectTimeout=15', '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'python3 -B -'], input=code.encode(), stdout=output, stderr=subprocess.PIPE, timeout=120)
(home / 'failed-array-download.stderr').write_bytes(child.stderr)
result = dict(passed=child.returncode == 0 and sha(destination) == expected,
    actual_exit_code=child.returncode, bytes=destination.stat().st_size, sha256=sha(destination),
    expected_sha256=expected, GPU_used=False, model_forward=False, remote_data_modified=False)
(home / 'failed-array-download.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
raise SystemExit(0 if result['passed'] else 1)
