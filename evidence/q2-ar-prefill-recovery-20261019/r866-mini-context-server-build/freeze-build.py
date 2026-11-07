# SPDX-License-Identifier: MIT
"""Freeze the isolated server relink against the latest retired owned window."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
P = H.parent / 'r864-q8-weight-hint-model-route'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H / 'masked-build-plan.json').exists()
old = read(P / 'window-plan.json')
v = read(P / 'verification.json')
ext = read(P / 'external-check.json')
root = P / old['label']
assert v['passed'] and v['external_passed'] and ext['passed']
assert sha(root / 'strong-closure.json') == v['strong_sha256']
assert sha(root / 'release.json') == v['release_sha256']
for name, pin in read(root / 'strong-closure.json')['artifact_hashes'].items():
    assert sha(root / name) == pin, name
assert read(H / 'masked-build-method-checks.json')['passed']
spec = importlib.util.spec_from_file_location('keeper', H / 'build-controller.py')
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)
p = read(H / 'validation-fixture.json')
p.update(previous_registry_event=ext['registry_tail'])
source = k.HELPER_SOURCE + '\np=' + repr(p) + '\n' + r'''
raw=Path(p['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==p['previous_registry_event'],'Predecessor changed'
p['previous_registry_sha256']=digest(raw)
before=precheck(p)
for row in p['installed_files']:
 f=Path(row['path'])
 assert f.stat().st_size==row['bytes'] and sha_file(f)==row['sha256'],str(f)
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
precheck(p,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),remote_stage=False,GPU_used=False,temperatures=thermal(p['cpu_limit_mc']))))
'''
command = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
    'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(command, input=source.encode(), capture_output=True, timeout=55)
(H / 'preflight.stdout').write_bytes(result.stdout)
(H / 'preflight.stderr').write_bytes(result.stderr)
(H / 'preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode)) + '\n')
assert result.returncode == 0, result.stderr.decode(errors='replace')
live = json.loads(result.stdout)
p.update(previous_registry_sha256=live['previous_registry_sha256'],
    predecessor=dict(label=old['label'], plan_sha256=sha(P / 'window-plan.json'),
        strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256']),
    source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
    authorization='Owner requests a new original Terminal Bench Mini with thinking off and embedded MTP on. '
        'Necessary prerequisite: isolated GPU-masked C17 HTTP response relink of committed context-error '
        'fix 525639a18 into the qualified R790 server; original model and every numerical image unchanged. '
        'Focused actual CTests and ASan/UBSan/LSan; no model request, installation, tuning, deployment, '
        'harness patch, optimization default change or future grant. Standing owner-waived FDs/ports and CPU100C.')
p.pop('test_fixture_only_not_admission')
for name in k.STAGED:
    f = R / p['local_inputs'][name]
    assert sha(f) == p['staged_sha256'][name] and f.stat().st_size == p['staged_sizes'][name]
k.validate(p)
(H / 'masked-build-plan.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
(H / 'masked-build-plan.sha256').write_text(sha(H / 'masked-build-plan.json') + '\n')
names = ['masked-build-plan.json', 'masked-build-plan.sha256', 'build-controller.py',
    'owned-build-helpers.py', 'build-case.py', 'build-review.py', 'launch-build.py', 'drive-build.py',
    'external-build-check.py', 'collect-build.py', 'safe-extraction.py']
(H / 'launcher-inputs.json').write_text(json.dumps({n:sha(H/n) for n in names}, indent=2) + '\n')
print(json.dumps(dict(passed=True, plan_sha256=sha(H / 'masked-build-plan.json'), admitted=False)))
