# SPDX-License-Identifier: MIT
"""Exercise the streaming raw publication reader on saved full256K model logs.

Only historical data is consumed. This is not another GPU run or an R636
performance result, and does not execute the pending final publication gate.
"""
import copy
import csv
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
spec = importlib.util.spec_from_file_location('r636_final_verifier', H / 'verify-result.py')
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)
old = H.parent / 'r623-ssm-lds-colour-model256k'
plan = checker.read(old / 'window-plan.json')
root = old / plan['label']
strong = checker.read(root / 'strong-closure.json')
assert strong['passed']
assert checker.sha(root / 'tokens.json') == strong['artifact_hashes']['tokens.json']
assert checker.sha(root / 'reference-frontiers.json') == strong['artifact_hashes']['reference-frontiers.json']
tokens = checker.read(root / 'tokens.json')
reference = checker.read(root / 'reference-frontiers.json')
assert reference['points'] == checker.read(H / 'reference-frontiers.json')['points']
references = {x['context']: x['native_output_ids'] for x in reference['points']}
assert list(references) == list(range(2048, 262145, 2048))
with (old / 'samples.csv').open() as stream:
    rows = list(csv.DictReader(stream))
assert len(rows) == 768
verified = 0
inputs = {}
for index, case in enumerate(plan['case_specs']):
    if case['profiled']:
        continue
    path = root / (str(index) + '-' + case['name'] + '.jsonl')
    wanted = strong['artifact_hashes'][path.name]
    assert checker.sha(path) == wanted, path.name
    verified += checker.check_raw_walk(checker.raw_events(path), case['name'], plan['depths'],
                                      tokens, references, rows)
    assert checker.sha(path) == wanted, path.name
    inputs[path.name] = wanted
assert verified == 768
source = root / '2-control-warmup.jsonl'
refused = []
for corruption in ('physical-prefix', 'input-hash', 'output-token', 'point-context', 'missing-point', 'exported-time'):
    def damaged_events():
        for event in checker.raw_events(source):
            kind = event['event']
            if kind == 'input' and corruption == 'physical-prefix':
                event['physical_ids'][0] += 1
            elif kind == 'input' and corruption == 'input-hash':
                event['physical_ids_sha256'] = '0' * 64
            elif kind == 'job' and corruption == 'output-token':
                event['output_ids'][0] += 1
            elif kind == 'walk_point' and corruption == 'point-context':
                event['prompt_tokens'] += 2048
            elif kind == 'walk_point' and corruption == 'missing-point':
                continue
            yield event
    damaged_rows = copy.deepcopy(rows)
    if corruption == 'exported-time':
        damaged_rows[0]['prefill_ns'] = str(int(damaged_rows[0]['prefill_ns']) + 1)
    try:
        checker.check_raw_walk(damaged_events(), 'control-warmup', plan['depths'],
                               tokens, references, damaged_rows)
    except AssertionError:
        refused.append(corruption)
    else:
        raise AssertionError('Corrupted raw publication accepted: ' + corruption)
result = dict(passed=True, GPU_used=False, new_R641_performance_result=False,
              final_R636_publication_gate_executed=False,
              historical_run=plan['label'], raw_frontiers_checked=verified,
              complete_output_tokens_checked=verified * 128,
              physical_prefixes_and_exported_integer_times_checked=True,
              reference_output_streams_unchanged=True,
              streaming_one_frontier_at_a_time=True, corruption_controls_refused=refused,
              raw_logs_sha256=inputs, verifier_source_sha256=checker.sha(H / 'verify-result.py'),
              test_source_sha256=checker.sha(Path(__file__)),
              historical_plan_sha256=checker.sha(old / 'window-plan.json'),
              normal_default_changed=False)
(H / 'raw-publication-CPU-controls.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
