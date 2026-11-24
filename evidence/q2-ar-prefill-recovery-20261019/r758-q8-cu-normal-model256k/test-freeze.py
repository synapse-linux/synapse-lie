# SPDX-License-Identifier: MIT
"""CPU-only live-admission negative controls, with the actual closed build."""
import copy
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('normal_model_freezer', H / 'freeze-plan.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
p = json.loads((H / 'method-draft.json').read_text())
prior, verified = m.closed_predecessor(p)
tail = json.loads((m.P / 'external-check.json').read_text())['registry_tail']
live = dict(boot_id=p['boot_id'], kfd=[], tail=tail,
    strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
    model_stat=p['model_assets']['qwen']['stat'], memory_available_kib=p['min_memory_available_kib'],
    disk_free_bytes=p['min_disk_free_bytes'], CPU_mC=[50000], profiler_sha256=p['profiler_sha256'],
    installed_files={r['path']: r['sha256'] for r in p['installed_files']},
    storage=p['expected_source_storage'], predecessor_artifacts=p['predecessor_artifact_hashes'],
    registry_sha256='0' * 64)
m.accept_live(p, prior, verified, live)
refused = []


def reject(label, change):
    bad = copy.deepcopy(live)
    change(bad)
    try:
        m.accept_live(p, prior, verified, bad)
    except (AssertionError, KeyError, TypeError, ValueError):
        refused.append(label)
    else:
        raise AssertionError('Accepted invalid admission: ' + label)


for key, value in [('boot_id', 'other'), ('kfd', [123]), ('strong_sha256', '0' * 64),
        ('release_sha256', '0' * 64), ('model_stat', {}), ('memory_available_kib', 0),
        ('disk_free_bytes', 0), ('CPU_mC', []), ('CPU_mC', [100001]), ('CPU_mC', [True]),
        ('profiler_sha256', '0' * 64), ('installed_files', {}), ('storage', {}),
        ('predecessor_artifacts', {}), ('registry_sha256', 'x' * 64), ('registry_sha256', '')]:
    reject(key + '-' + repr(value), lambda d, k=key, v=value: d.__setitem__(k, v))
for key, value in [('boot_id', 'other'), ('event', 'window_admission'), ('label', 'other'),
        ('strong_closure_sha256', '0' * 64), ('receipt_sha256', '0' * 64),
        ('receipt', '/tmp/foreign-receipt'), ('future_grant', True)]:
    reject('tail-' + key, lambda d, k=key, v=value: d['tail'].__setitem__(k, v))
for key in ('bytes', 'inode', 'device', 'mtime_ns', 'ctime_ns'):
    reject('model-' + key, lambda d, k=key: d['model_stat'].__setitem__(k, d['model_stat'][k] + 1))
for name in p['predecessor_artifact_hashes']:
    reject('critical-' + name, lambda d, n=name: d['predecessor_artifacts'].__setitem__(n, '0' * 64))
out = dict(passed=True, CPU_only=True, GPU_used=False, simulated_live_admission=True,
    real_closed_predecessor_verified=True, all7364_closed_hashes_verified=True,
    negative_controls=refused, future_grant=False)
(H / 'freeze-checks.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, CPU_only=True, GPU_used=False, refused=len(refused))))
