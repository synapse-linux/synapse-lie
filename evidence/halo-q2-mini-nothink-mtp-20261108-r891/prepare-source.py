# SPDX-License-Identifier: MIT
"""New Mini identity after a local pre-stage receipt-reader error; same suite."""
import ast
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[1]
OLD = H.parent / 'halo-q2-mini-nothink-mtp-20261108-r890'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


assert not (H / 'plan-draft.json').exists()
assert read(OLD / 'automatic-freeze-exit.json')['actual_exit_code'] == 1
assert not (OLD / 'window-plan.json').exists() and not (OLD / 'fresh-predecessor-exit.json').exists()
assert not (OLD / 'actual-admission.json').exists()
names = ['common.py', 'external-check.py', 'q2_process.py', 'review.py', 'session.py', 'trial_result.py',
         'launch-window.py', 'read-status.py', 'collect.py', 'make-summary.py', 'test-preparation.py',
         'freeze.py', 'start-when-ready.py', 'artifact.py', 'normal-build-binding.json']
for name in names:
    (H / name).write_bytes((OLD / name).read_bytes())
reader = R / 'tools/qualification/q8-normal-delivery-retirement.py'
assert sha(reader) == '09f0a97a55b71544de3233b37e19d4d9aae49e74e7e3f5b1959ba3d059c6367a'
(H / 'predecessor.py').write_bytes(reader.read_bytes())
old = (OLD / 'window-runner.py').read_text()
assert old.count('lie-q2-mini-mtp-r890-') == 1
new = old.replace('lie-q2-mini-mtp-r890-', 'lie-q2-mini-mtp-r891-')
(H / 'window-runner.py').write_text(new)
functions = lambda s: {n.name: ast.dump(n) for n in ast.parse(s).body if isinstance(n, ast.FunctionDef)}
a, b = functions(old), functions(new)
assert a.keys() == b.keys() and {n for n in a if a[n] != b[n]} == {'validate'}
p = read(OLD / 'plan-draft.json')
p['label'] = H.name
for job in p['evaluation']['jobs']:
    assert 'r890-' in job['job_name']
    job['job_name'] = job['job_name'].replace('r890-', 'r891-')
for name in p['local_inputs']:
    if name != 'synapse-lie-server':
        p['local_inputs'][name] = str((H / name).relative_to(R))
    p['staged_sha256'][name] = sha(R / p['local_inputs'][name])
assert p['server_sha256'] == sha(R / p['local_inputs']['synapse-lie-server'])
p['runner_source_sha256'] = sha(H / 'window-runner.py')
p['owner_direction'] = ('The requested original Mini is unchanged: thinking OFF, embedded MTP ON, '
    '19 original tasks/C1/one attempt, same qualified R886 server and original harness/sampling/timeouts. '
    'R890 failed locally before SSH/freeze/stage because its reader requested the profiler collection field '
    'instead of the canonical walk field. Preserve that failed attempt. New R891 fixes only the local '
    'receipt reader and owned identity. Actual R888 completed all768 frontiers and109artifact hashes, '
    'strong/release/external verification. Fresh live boot/registry/KFD/model/resource/CPU100C gates remain. '
    'Standing owner-waived FDs/ports; no remote build/install/tuning, task retry or future grant.')
p['previous_local_attempt'] = dict(label=OLD.name, actual_freeze_exit_code=1, remote_stage=False,
    task_started=False, failure_sha256=sha(OLD / 'automatic-freeze-thermal/command.log'))
(H / 'plan-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
record = dict(passed=True, GPU_used=False, admitted=False, remote_stage=False,
    original_test_helpers_identical=all(sha(H / n) == sha(OLD / n) for n in names),
    original_session_identical=True, original_failed_attempt_preserved=True,
    actual_R888_receipt_reader_verified=True, server_sha256=p['server_sha256'],
    normal_build_binding_sha256=sha(H / 'normal-build-binding.json'),
    corrected_reader_sha256=sha(H / 'predecessor.py'),
    source_sha256={n: sha(H / n) for n in names if n.endswith('.py')}, future_grant=False)
(H / 'preparation.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(passed=True, label=p['label'], server_sha256=p['server_sha256'], new_GPU_work=False)))
