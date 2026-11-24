# SPDX-License-Identifier: MIT
"""Saved Mini retirement replay and fail-closed local handover checks."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
spec = importlib.util.spec_from_file_location('future_freeze', H / 'freeze-build.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
old = R / 'evidence/halo-q2-mini-nothink-mtp-20261107-r848'
root = old / old.name
result = module.verify_retirement(old, old.name, sha(old / 'window-plan.json'))
assert result['passed'] and result['verified']['artifact_hashes_verified'] == 790
assert result['original_all_tasks_passed'] is False and result['original_reward_one'] == 12
raw = [read(old / 'window-plan.json'), read(old / 'collection-verification.json'),
       read(root / 'strong-closure.json'), read(root / 'release.json'),
       read(root / 'external-check.json'), read(root / 'external-check-exit.json')]
refused = []


def reject(name, records):
    try:
        module.bindings(*records)
    except (AssertionError, KeyError, TypeError):
        refused.append(name)
    else:
        raise AssertionError('Accepted invalid retirement: ' + name)


for name, index, field, value in [
    ('unverified-inventory', 1, 'inventory_verified', False),
    ('collection-failed', 1, 'passed', False),
    ('external-unverified', 1, 'external_passed', False),
    ('external-failed', 4, 'passed', False),
    ('external-exit', 5, 'actual_exit_code', 7),
    ('wrong-release-plan', 3, 'plan_sha256', '0' * 64),
    ('wrong-strong-label', 2, 'label', 'foreign'),
    ('future-release-grant', 3, 'future_grant', True),
    ('future-strong-grant', 2, 'future_grant', True),
    ('verdict-overwritten', 3, 'passed', False),
    ('inventory-count', 1, 'artifact_hashes_verified', 789),
    ('wrong-strong-hash', 3, 'strong_closure_sha256', '0' * 64),
    ('wrong-release-hash', 4, 'release_sha256', '0' * 64),
    ('model-metadata-changed', 4, 'model_metadata_unchanged', False),
    ('container-query-failed', 4, 'container_query_exit', 1),
    ('container-remains', 4, 'owned_containers_remaining', ['CPU-synthetic']),
    ('one-external-scan', 4, 'scans', raw[4]['scans'][:1]),
    ('one-strong-scan', 2, 'scans', raw[2]['scans'][:1]),
]:
    records = copy.deepcopy(raw)
    records[index][field] = value
    reject(name, records)
for source in ['external', 'strong']:
    for index in [0, 1]:
        records = copy.deepcopy(raw)
        scans = records[4 if source == 'external' else 2]['scans']
        scans[index]['kfd'] = [123]
        reject(source + '-KFD-' + str(index), records)
        records = copy.deepcopy(raw)
        scans = records[4 if source == 'external' else 2]['scans']
        group = next(iter(scans[index]['groups']))
        scans[index]['groups'][group] = [123]
        reject(source + '-group-' + str(index), records)
for field, value in [('event', 'window_admit'), ('boot_id', 'foreign-boot'),
                     ('label', 'foreign-window'), ('future_grant', True),
                     ('receipt_sha256', '0' * 64), ('strong_closure_sha256', '0' * 64)]:
    records = copy.deepcopy(raw)
    records[4]['registry_tail'][field] = value
    reject('registry-' + field, records)
# A terminal workload failure does not turn verified retirement into occupancy.
# This is an artificial records-only fixture, not a change to R848 verdicts.
failure = copy.deepcopy(raw)
failure[1]['original_operational_passed'] = failure[2]['passed'] = failure[3]['passed'] = False
assert module.bindings(*failure)['original_operational_passed'] is False
# Exercise the actual future freezer, with network execution forbidden. The
# current Mini lacks terminal collection, so it must stop before any SSH call.
network_calls = []


def forbidden_network(*args, **kwargs):
    network_calls.append((args, kwargs))
    raise AssertionError('Attempted network before terminal Mini collection')


module.subprocess.run = forbidden_network
try:
    module.main()
except FileNotFoundError as exc:
    assert Path(exc.filename).name == 'collection-verification.json'
else:
    raise AssertionError('Active/uncollected Mini admitted a new build')
assert not network_calls and not (H / 'masked-build-plan.json').exists()
out = dict(passed=True, CPU_only=True, saved_actual_Mini_replayed='R848',
    actual_saved_artifact_hashes_verified=790, refused_retirement_mutations=refused,
    original_failed_task_verdicts_preserved=True,
    terminal_operational_failure_is_not_occupancy=True,
    actual_R867_uncollected_before_any_network=True, actual_network_calls=0,
    actual_remote_stage=False, GPU_used=False, new_model_request=False,
    model_payload_hashed=False, frozen_admission_plan_created=False,
    source_sha256={n:sha(H/n) for n in ['freeze-build.py', 'test-freeze-gates.py']},
    future_grant=False)
(H / 'freeze-gate-checks.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
