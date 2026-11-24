# SPDX-License-Identifier: MIT
"""Prepare one new owner-requested original Mini; preserve all earlier runs."""
import ast
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[1]
O = H.parent / 'halo-q2-mini-nothink-mtp-20261107-r867'
B = R / 'evidence/q2-ar-prefill-recovery-20261019/r870-q8-weight-hint-model256k'
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert not (H / 'plan-draft.json').exists()
verified = read(B / 'verification.json')
external = read(B / 'external-check.json')
assert verified['passed'] and verified['external_passed'] and external['passed']
prior = B / read(B / 'window-plan.json')['label']
assert sha(prior / 'strong-closure.json') == verified['strong_sha256']
assert sha(prior / 'release.json') == verified['release_sha256']
for name, expected in read(prior / 'strong-closure.json')['artifact_hashes'].items():
    assert sha(prior / name) == expected, name

names = ['common.py', 'external-check.py', 'q2_process.py', 'review.py',
         'session.py', 'trial_result.py', 'launch-window.py', 'read-status.py',
         'collect.py', 'make-summary.py', 'test-preparation.py']
for name in names:
    (H / name).write_bytes((O / name).read_bytes())
original = (O / 'window-runner.py').read_text()
assert original.count('lie-q2-mini-mtp-r867-') == 1
runner = original.replace('lie-q2-mini-mtp-r867-', 'lie-q2-mini-mtp-r871-')
(H / 'window-runner.py').write_text(runner)
functions = lambda s: {n.name: ast.dump(n, include_attributes=False)
                      for n in ast.parse(s).body if isinstance(n, ast.FunctionDef)}
a, b = functions(original), functions(runner)
assert {n for n in a if a[n] != b[n]} == {'validate'}
p = read(O / 'window-plan.json')
p['label'] = H.name
for job in p['evaluation']['jobs']:
    job['job_name'] = job['job_name'].replace('r867-', 'r871-')
for name in p['local_inputs']:
    if name != 'synapse-lie-server':
        p['local_inputs'][name] = str((H / name).relative_to(R))
    assert sha(R / p['local_inputs'][name]) == (p['server_sha256'] if name == 'synapse-lie-server' else sha(H / name))
    p['staged_sha256'][name] = sha(R / p['local_inputs'][name])
p['runner_source_sha256'] = sha(H / 'window-runner.py')
p.pop('local_validation', None)
tail = external['registry_tail']
p.update(previous_registry_event=tail,
         previous_strong_path=str(Path(tail['receipt']).parent / 'strong-closure.json'),
         previous_strong_sha256=verified['strong_sha256'])
p['owner_direction'] = ('Fresh owner request: launch Terminal Bench Mini with thinking OFF and embedded MTP ON. '
    'One original Core-19 suite, one attempt per task, C1, context256K/Yarn2/chunk2048/output16384, '
    'automatic RAM KV and live cache ON. Reuse the last qualified R866 server, exact R790 model and39 R757 '
    'numerical images with committed HTTP response fix525639a18. The private Q8 hint integration is not built '
    'or included. Original Mini/Harbor/tasks/prompts/verifiers/sampling/timeouts unchanged. GLM off; standing '
    'owner waiver of five FDs/ports, live gates and CPU100C retained. Previous suites remain immutable. No future grant.')
p['predecessor_state'] = ('R870 canonical Q8 hint comparison is strongly closed, released and externally verified; '
    'positive AR evidence exists but normal delivery remains unbuilt. This new Mini uses the already qualified '
    'R866 server unchanged and does not qualify or promote the private hint.')
(H / 'plan-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
record = dict(passed=True, GPU_used=False, previous_suite_preserved=True,
              original_session_identical=sha(H / 'session.py') == sha(O / 'session.py'),
              original_test_helpers_identical=all(sha(H / n) == sha(O / n) for n in names),
              sole_runner_change='Owned job prefix r867 to r871',
              server_sha256=p['server_sha256'], predecessor_release_sha256=verified['release_sha256'],
              all39_numerical_images_unchanged=True,
              source_sha256={n: sha(H / n) for n in names})
(H / 'preparation.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(passed=True, new_GPU_work=False, label=p['label'], server_sha256=p['server_sha256'])))
