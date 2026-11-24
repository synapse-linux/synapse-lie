# SPDX-License-Identifier: MIT
"""Remote read-only parser replay; emit categories, never response/command text."""
from collections import Counter
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/halo-q2-mini-nothink-mtp-20261107-r867')
raw = (root/'plan.json').read_bytes()
assert hashlib.sha256(raw).hexdigest() == '5f851422e793d31bece391c2008326309e8d700dcba0668e7a19cca232c68ce3'
plan = json.loads(raw)
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip() == plan['boot_id']
source = Path(plan['harbor_original_source_root'])/'agents/terminus_2/terminus_json_plain_parser.py'
assert hashlib.sha256(source.read_bytes()).hexdigest() == 'ba7eeaeb28e2f72ecdc5850617c77cc571692c68698306637cc2cfed41130688'
spec = importlib.util.spec_from_file_location('original_Harbor_JSON_parser_review', source)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
parser = module.TerminusJSONPlainParser()
assert parser.required_fields == ['analysis', 'plan', 'commands']
# These are parser fixtures only. Parsed keystrokes are data and never executed.
synthetic = json.dumps(dict(analysis='', plan='', commands=[dict(
    keystrokes='SYNTHETIC_NOT_EXECUTED', duration=1)]))
good = parser.parse_response(synthetic)
assert not good.error and good.commands[0].keystrokes == 'SYNTHETIC_NOT_EXECUTED'
assert parser.parse_response('{}').error.startswith('Missing required fields:')
assert parser.parse_response('CPU_ONLY_NOT_JSON').error == 'No valid JSON found in response'
job = plan['evaluation']['jobs'][0]
trials = [p for p in (root/'q2/benchmark/jobs'/job['job_name']).glob('*__*') if p.is_dir()]
assert len(trials) == 1
receipt = trials[0]/'result.json'
assert hashlib.sha256(receipt.read_bytes()).hexdigest() == 'a843f89ea58c91d915ae7f8acd1c9c4e8426ad93835338847d2b8c6ea9e61f61'
assert json.loads(receipt.read_bytes()).get('finished_at')
trajectory = trials[0]/'agent/trajectory.json'
bits = trajectory.read_bytes()
assert len(bits) <= 4*1024**2 and not trajectory.is_symlink()
assert hashlib.sha256(bits).hexdigest() == '7768dbc26737e88f1ca34cf17125dd471fd2257e7ec86a8bc1ff45a41ca5ab12'
value = json.loads(bits)
assert not value.get('continued_trajectory_ref')


def category(error):
    if not error:
        return 'accepted'
    if error == 'No valid JSON found in response':
        return 'no_JSON_object'
    if error.startswith('Invalid JSON:'):
        return 'invalid_JSON_syntax'
    if error == 'Response must be a JSON object':
        return 'wrong_root_type'
    if error.startswith('Missing required fields:'):
        return 'missing_required_fields'
    if error == "Field 'commands' must be an array":
        return 'commands_wrong_type'
    for expression, label in [
        (r'Command [0-9]+ must be an object', 'command_wrong_type'),
        (r"Command [0-9]+ missing required 'keystrokes' field", 'keystrokes_missing'),
        (r"Command [0-9]+ 'keystrokes' must be a string", 'keystrokes_wrong_type'),
    ]:
        if re.fullmatch(expression, error):
            return label
    return 'unclassified_error'


counts = Counter()
missing = Counter()
raw_JSON = Counter()
message_digests = Counter()
native = 0
for step in value['steps']:
    if step.get('source') != 'agent' or step.get('is_copied_context'):
        continue
    contents = [r.get('content') or '' for r in
                (step.get('observation') or {}).get('results', [])]
    if not any(x.startswith('Previous response had parsing errors:') for x in contents):
        continue
    native += 1
    text = step['message']
    assert isinstance(text, str) and len(text.encode()) < 1024**2
    result = parser.parse_response(text)
    key = category(result.error)
    counts[key] += 1
    message_digests[hashlib.sha256(text.encode()).hexdigest()] += 1
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        raw_JSON['not_standalone_JSON'] += 1
    else:
        raw_JSON['standalone_JSON'] += 1
        if isinstance(parsed, dict):
            for field in parser.required_fields:
                if field not in parsed:
                    missing[field] += 1
assert native == 417
assert counts['accepted'] == 0 and counts['unclassified_error'] == 0
print(json.dumps(dict(
    schema='lie.original-Harbor-terminal-parser-category-replay.v1',
    observed_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
    task=job['task'], parser_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    trajectory_sha256=hashlib.sha256(bits).hexdigest(), native_parsing_error_turns=native,
    original_parser_replay_categories=dict(counts), standalone_JSON_categories=dict(raw_JSON),
    standalone_missing_required_fields=dict(missing),
    unique_failed_response_hashes=len(message_digests),
    largest_identical_failed_response_count=max(message_digests.values()),
    synthetic_parser_checks_passed=3, native_failure_classification_complete=True,
    commands_executed=0, raw_response_transferred=False, raw_command_transferred=False,
    raw_feedback_transferred=False, original_harness_changed=False,
    model_request=False, GPU_used=False, future_grant=False)))
