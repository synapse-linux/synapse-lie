# SPDX-License-Identifier: MIT
"""Prepare the requested original Mini without touching the active GPU window."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[1]
OLD = H.parent / 'halo-q2-mini-nothink-mtp-20261107-r871'
KIT = H.parent / 'q2-ar-prefill-recovery-20261019/r889-ssm-weight-stream-build-kit'
BUILD = H.parent / 'q2-ar-prefill-recovery-20261019/r886-q8-weight-hint-normal-build-retry'
PRIOR = H.parent / 'q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


assert not (H / 'plan-draft.json').exists(), 'Never overwrite a prepared run'
names = ['common.py', 'external-check.py', 'q2_process.py', 'review.py',
         'session.py', 'trial_result.py', 'launch-window.py', 'read-status.py',
         'collect.py', 'make-summary.py', 'test-preparation.py']
for name in names:
    (H / name).write_bytes((OLD / name).read_bytes())
for name in ('artifact.py', 'predecessor.py'):
    (H / name).write_bytes((KIT / name).read_bytes())
artifact = load('mini_normal_artifact', H / 'artifact.py')
binding = artifact.bind_collected(BUILD)
(H / 'normal-build-binding.json').write_text(json.dumps(binding, indent=2) + '\n')
old_runner = (OLD / 'window-runner.py').read_text()
assert old_runner.count('lie-q2-mini-mtp-r871-') == 1
runner = old_runner.replace('lie-q2-mini-mtp-r871-', 'lie-q2-mini-mtp-r890-')
(H / 'window-runner.py').write_text(runner)
functions = lambda s: {n.name: ast.dump(n, include_attributes=False)
                      for n in ast.parse(s).body if isinstance(n, ast.FunctionDef)}
a, b = functions(old_runner), functions(runner)
assert a.keys() == b.keys() and {n for n in a if a[n] != b[n]} == {'validate'}
p = read(OLD / 'window-plan.json')
p['label'] = H.name
for job in p['evaluation']['jobs']:
    job['job_name'] = job['job_name'].replace('r871-', 'r890-')
server = BUILD / binding['label'] / 'workspace/build/model/synapse-lie-server'
strong = read(BUILD / binding['label'] / 'strong-closure.json')
relative = str(server.relative_to(BUILD / binding['label']))
assert sha(server) == strong['artifact_hashes'][relative]
p['server_sha256'] = sha(server)
p['local_inputs']['synapse-lie-server'] = str(server.relative_to(R))
build_receipt = BUILD / binding['label'] / 'workspace/build/build-receipt.json'
assert sha(build_receipt) == strong['artifact_hashes']['workspace/build/build-receipt.json']
p['server_build_proof_sha256'] = sha(build_receipt)
for name in p['local_inputs']:
    if name != 'synapse-lie-server':
        p['local_inputs'][name] = str((H / name).relative_to(R))
    p['staged_sha256'][name] = sha(R / p['local_inputs'][name])
p['runner_source_sha256'] = sha(H / 'window-runner.py')
prior = read(PRIOR / 'window-plan.json')
assert p['boot_id'] == prior['boot_id'] and p['model_assets'] == prior['model_assets']
for key in ('local_validation', 'previous_registry_event', 'previous_registry_sha256',
            'previous_strong_path', 'previous_strong_sha256'):
    p.pop(key, None)
p['scope'] = ('Owner-requested original Terminal Bench Mini Core-19, C1, thinking OFF, embedded MTP ON, '
    'saved qualified normal R886 server. Original tasks/agent/verifiers/sampling/timeouts and one attempt '
    'per task are unchanged. Automatic RAM KV and live cache. No build/install/tuning/model hash, '
    'conversion/foreign cleanup/deployment/future grant. Owned retirement, strong closure, release and '
    'independent external verification. Three original unscored admission requests remain unchanged.')
p['owner_direction'] = ('Launch one new original Mini with --thinking off --mtp after the active R888 '
    'canonical campaign has actually retired and its collection/external verification passes. '
    'Use the actual normal R886 shared-core server, qualified by 38 CTests and R887 actual AR/MTP '
    'model gates. No normal-build performance promotion is inferred. Keep context262144/Yarn2, '
    'chunk2048/output16384, C1, auto RAM KV and live cache. GLM is off; standing owner-waived '
    'five-FD/port policy, CPU100C and fresh live ownership checks remain. No overlapping workload, '
    'original harness patch, automatic retry or future grant.')
p['predecessor_state'] = 'Pending actual R888 terminal receipts; not frozen, staged or admitted.'
p['normal_build_binding_sha256'] = sha(H / 'normal-build-binding.json')
p['earlier_suite'] = dict(label=read(OLD / 'window-plan.json')['label'],
    plan_sha256=sha(OLD / 'window-plan.json'), preserved=True, not_reused_as_new_result=True)
(H / 'plan-draft.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
record = dict(passed=True, GPU_used=False, admitted=False, remote_stage=False,
    previous_suite_preserved=True, original_session_identical=sha(H / 'session.py') == sha(OLD / 'session.py'),
    original_test_helpers_identical=all(sha(H / n) == sha(OLD / n) for n in names),
    sole_runner_change='Owned job prefix r871 to r890; every other function exact',
    server_sha256=p['server_sha256'], actual_normal_build_ctests=38,
    source_sha256={n: sha(H / n) for n in names + ['artifact.py', 'predecessor.py', 'window-runner.py', 'prepare-source.py']},
    normal_build_binding_sha256=sha(H / 'normal-build-binding.json'),
    prior_campaign_plan_sha256=sha(PRIOR / 'window-plan.json'))
(H / 'preparation.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(passed=True, new_GPU_work=False, label=p['label'], server_sha256=p['server_sha256'])))
