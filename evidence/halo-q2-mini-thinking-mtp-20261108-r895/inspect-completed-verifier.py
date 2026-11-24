# SPDX-License-Identifier: MIT
"""Read the verifier of one completed reward-zero task without changing it."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
REFERENCE = HOME / 'inspect-live-verifier-classification.py'
REFERENCE_PIN = 'e4eaa08e0bc5a1490e40c66c433b03af5e040f853aadfb50ec41a365f6eefc0d'
CLASSIFIER_PIN = 'f10f54e5e39f9bcff74256c869e98d3f67d57b7a4e58250a9773fd99056b92ea'
PLAN_PIN = '4436fba3ecb3adbca40b122160117146f67443da83c6fa5de2550d0164c43f8b'
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('number', type=int, choices=range(1, 20))
number = parser.parse_args().number
assert sha(HOME / 'window-plan.json') == PLAN_PIN
assert sha(HOME.parents[1] / 'tools/qualification/mini_verifier_evidence.py') == CLASSIFIER_PIN
plan = json.loads((HOME / 'window-plan.json').read_bytes())
audit_path = HOME / f'completed-task-{number}-phase-timing-qualified-audit.json'
audit = json.loads(audit_path.read_bytes())
assert audit['actual_exit_code'] == 0 and audit['read_only'] is True
native = audit['observation']
assert native['plan_sha256'] == PLAN_PIN
assert native['task'] == plan['evaluation']['jobs'][number - 1]['task']
assert native['native_passed'] is False and native['original_reward'] == {'reward': 0.0}
assert native['exception_type'] is None
assert len(native['native_result_sha256']) == 64
output = f'completed-task-{number}-verifier-evidence.json'
binding = HOME / f'completed-task-{number}-verifier-source-binding.json'
assert not (HOME / output).exists() and not binding.exists()
assert sha(REFERENCE) == REFERENCE_PIN
source = REFERENCE.read_text()
changes = {
    "off = HOME.parent/'halo-q2-mini-nothink-mtp-20261108-r893'": 'off = HOME',
    '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741': PLAN_PIN,
    'run/halo-q2-mini-nothink-mtp-20261108-r893': 'run/' + plan['label'],
    "for job in plan['evaluation']['jobs']:":
        f"for job in [plan['evaluation']['jobs'][{number - 1}]]:",
    " task=job['task'];assert native['task_name'] in(task,'terminal-bench/'+task)":
        f" assert sha(native_raw)=={native['native_result_sha256']!r}\n"
        " task=job['task'];assert native['task_name'] in(task,'terminal-bench/'+task)",
    'assert len(rows)>=4': 'assert len(rows)==1',
    'original-live-verifier-replay.json': output,
}
for before, after in changes.items():
    assert source.count(before) == (2 if before == 'original-live-verifier-replay.json' else 1), before
    source = source.replace(before, after)
ast.parse(source)
record = dict(reference_source_sha256=REFERENCE_PIN, classifier_source_sha256=CLASSIFIER_PIN,
    plan_sha256=PLAN_PIN, original_task_number=number, task=native['task'],
    native_receipt_sha256=native['native_result_sha256'], prior_native_read_sha256=sha(audit_path),
    transformed_local_reader_sha256=hashlib.sha256(source.encode()).hexdigest(),
    scoped_reader_changes=changes, read_only=True, new_model_request=False,
    original_harness_modified=False, native_rewards_unchanged=True, future_grant=False)
with binding.open('x') as target:
    json.dump(record, target, indent=2)
    target.write('\n')
exec(compile(source, str(REFERENCE), 'exec'), dict(__file__=__file__, __name__='__main__'))
