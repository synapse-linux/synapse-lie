# SPDX-License-Identifier: MIT
"""CPU-only readiness/pin checks; no controller launch, network or remote work."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tempfile

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
spec = importlib.util.spec_from_file_location('after_mini', H / 'after-mini-build.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
old = R / 'evidence/halo-q2-mini-nothink-mtp-20261107-r848'
old_sha = sha(old / 'window-plan.json')
actual = module.ready(old, old_sha)
assert actual['complete'] and not actual['all_tasks_passed'] and actual['reward_one'] == 12
refused = []
with tempfile.TemporaryDirectory(prefix='CPU-after-Mini-', dir=H) as tmp:
    directory = Path(tmp)
    assert module.ready(directory, old_sha) is None
    verified, summary = (read(old / n) for n in ['collection-verification.json', 'task-summary.json'])

    def save(v, s):
        (directory / 'collection-verification.json').write_text(json.dumps(v))
        (directory / 'task-summary.json').write_text(json.dumps(s))
        (directory / 'task-summary.csv').write_bytes((old / 'task-summary.csv').read_bytes())

    save(verified, summary)
    assert module.ready(directory, old_sha) == actual
    for name, source, key, value in [
        ('wrong-plan', 'summary', 'plan_sha256', '0' * 64),
        ('unverified-inventory', 'verified', 'inventory_verified', False),
        ('external-failed', 'verified', 'external_passed', False),
        ('operational-failed', 'verified', 'original_operational_passed', False),
        ('review-failed', 'verified', 'original_review_passed', False),
        ('partial-summary', 'summary', 'complete', False),
        ('missing-task', 'summary', 'completed', 18),
    ]:
        v, s = copy.deepcopy(verified), copy.deepcopy(summary)
        (v if source == 'verified' else s)[key] = value
        save(v, s)
        try:
            module.ready(directory, old_sha)
        except AssertionError:
            refused.append(name)
        else:
            raise AssertionError('Accepted readiness defect: ' + name)
    save(verified, summary)
    (directory / 'task-summary.csv').unlink()
    assert module.ready(directory, old_sha) is None
    payload = directory / 'test-source.txt'
    payload.write_text('CPU-only source-pin fixture\n')
    record = dict(schema='lie.after-mini-Q8-host-build-inputs.v1',
        required_Mini_plan_sha256=module.MINI_SHA,
        model_inference_authorized_by_controller=False,
        files={'test-source.txt':sha(payload)})
    module.verify_inputs(record, directory)
    payload.write_text('changed\n')
    try:
        module.verify_inputs(record, directory)
    except AssertionError:
        refused.append('changed-source-pin')
    else:
        raise AssertionError('Changed source accepted')
    wrong = copy.deepcopy(record)
    wrong['model_inference_authorized_by_controller'] = True
    try:
        module.verify_inputs(wrong, directory)
    except AssertionError:
        refused.append('model-inference-authority')
    else:
        raise AssertionError('Model authority accepted')
    missing = copy.deepcopy(record)
    missing['files'] = {'missing-source.txt':'0' * 64}
    try:
        module.verify_inputs(missing, directory)
    except AssertionError:
        refused.append('missing-source')
    else:
        raise AssertionError('Missing source accepted')
current = module.ready(module.MINI, module.MINI_SHA)
out = dict(passed=True, CPU_only=True, saved_actual_complete_Mini_ready=True,
    original_reward0_tasks_are_not_a_new_quality_gate=True,
    incomplete_or_missing_collection_is_not_readiness=True, refused_conditions=refused,
    current_Mini_ready=current is not None, actual_network_calls=0, remote_stage=False,
    controller_started=False, model_inference=False, GPU_used=False,
    source_sha256={n:sha(H/n) for n in ['after-mini-build.py', 'check-after-mini-controller.py']},
    future_grant=False)
(H / 'after-mini-controller-checks.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
