# SPDX-License-Identifier: MIT
"""Resume only saved CPU replay after the collector's stale reader filename."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
p = read(H / 'window-plan.json')
r = H / p['label']
strong = read(r / 'strong-closure.json')
review = read(r / 'independent-review.json')
assert strong['passed'] and review['passed']
assert read(H / 'actual-window-driver-result.json')['actual_child_exit_code'] == 0
assert read(H / 'external-check.json')['passed'] and read(H / 'external-check-exit.json')['actual_exit_code'] == 0
assert read(H / 'remote-full-array-replay-exit.json')['actual_exit_code'] == 1
assert 'review-hc-down-buffer-window.py' in (H / 'remote-full-array-replay.stderr').read_text()
for name in ('replay-source.py', 'remote-full-array-replay.json', 'remote-full-array-replay.stderr', 'remote-full-array-replay-exit.json'):
    target = H / (name + '.first-failure')
    target.write_bytes((H / name).read_bytes())
tree = ast.parse((H / 'collect.py').read_text())
codes = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
         and n.value.startswith('import hashlib,importlib.util,json,os,resource,signal\n')]
assert len(codes) == 1
code = codes[0]
for old, new in [('review-hc-down-buffer-window.py', 'review-hc-down-unroll4-window.py'),
                 ('actual_native_control_and_buffer_module_bound', 'actual_native_control_and_unroll_module_bound')]:
    assert code.count(old) == 1
    code = code.replace(old, new)
remote = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + p['label']
code = code.replace('ROOT', repr(remote))
anchor = '\ntemp(None,None)\nprint(json.dumps('
assert code.count(anchor) == 1
code = code.replace(anchor, "\nfor name,want in s['artifact_hashes'].items():assert sha(r/name)==want,name\n" + anchor)
compile(code, 'corrected-HC-saved-CPU-replay', 'exec')
(H / 'replay-source.py').write_text(code)
ssh = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
       '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -']
actual = subprocess.run(ssh, input=code.encode(), capture_output=True, timeout=720)
(H / 'remote-full-array-replay.json').write_bytes(actual.stdout)
(H / 'remote-full-array-replay.stderr').write_bytes(actual.stderr)
(H / 'remote-full-array-replay-exit.json').write_text(json.dumps(dict(actual_exit_code=actual.returncode)) + '\n')
assert actual.returncode == 0, actual.stderr.decode(errors='replace')
replay = json.loads(actual.stdout)
assert replay['passed'] and replay['identical_to_frozen_review'] and not replay['GPU_used']
assert replay['artifact_hashes_verified'] == strong['artifact_hashes']
local = 0
for name, digest in strong['artifact_hashes'].items():
    if name != 'k16-unroll4/arrays.bin.gz':
        assert sha(r / name) == digest, name
        local += 1
out = dict(passed=True, original_GPU_workload_exit_code=0, original_frozen_review_exit_code=0,
    original_collector_failed_on_stale_filename=True, collector_failure_preserved=True,
    frozen_reviewer_changed=False, local_artifact_hashes_verified=local,
    artifact_hashes_verified=len(strong['artifact_hashes']), raw_arrays_retained_remote=True,
    raw_arrays_collected_locally=False, full_array_CPU_replay=True,
    all_artifacts_rehashed_before_and_after_replay=True, actual_launch_exit=0, external_passed=True,
    strong_sha256=sha(r / 'strong-closure.json'), release_sha256=sha(r / 'release.json'),
    quality_assessed=False, operator_performance_assessed=True, model_performance_assessed=False,
    new_GPU_work=False, future_grant=False)
(H / 'verification.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
