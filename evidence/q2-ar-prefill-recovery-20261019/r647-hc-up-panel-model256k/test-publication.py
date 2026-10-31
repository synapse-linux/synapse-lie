# SPDX-License-Identifier: MIT
"""Check publication arithmetic against saved full-context historical samples.

This CPU-only fixture validates the metric checker, not R641 performance,
its GPU gates, its still-active workload, or a publication decision.
"""
import copy
import csv
import hashlib
import importlib.util
import json
import math
import tempfile
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


spec = importlib.util.spec_from_file_location('r647_publication', H / 'publish-result.py')
publisher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publisher)
historical = H.parent / 'r641-attention-wave-model256k'
plan = read(historical / 'window-plan.json')
root = historical / plan['label']
review_path = root / 'independent-review.json'
assert sha(review_path) == read(root / 'strong-closure.json')['artifact_hashes'][review_path.name]
review = read(review_path)
assert review['passed']
source = (H / 'analyze-result.py').read_text()
start = source.index('samples=[];metrics={}')
end = source.index("for profile in review['profiles']:")
body = source[start:end]
# As in the existing metric fixture, old SSM policy metadata is not a Q2
# loaded-image witness. Only arithmetic/CSV is exercised; real GPU gates remain.
guard = " assert run['policy']['actual_image_roles']==['parent','candidate','carry'] and run['policy']['private_OFF_module_residency_proven']\n"
assert body.count(guard) == 1
body = body.replace(guard, '')
with tempfile.TemporaryDirectory() as temp:
    namespace = dict(runs=copy.deepcopy(review['runs']), review=review,
                     p=plan, H=Path(temp), csv=csv, math=math)
    exec(compile(body, '<actual-R641-metric-export>', 'exec'), namespace)
    with (Path(temp) / 'samples.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    result = {key: namespace[key] for key in ('points', 'context_orders', 'aggregate', 'pairs')}
    result['walk_aggregates'] = namespace['metrics']
    publisher.check_metrics(result, rows)
    refused = []
    controls = ('missing-row', 'duplicate-context', 'unknown-case', 'changed-duration',
                'invalid-duration', 'changed-sample-rate', 'wrong-warmup',
                'changed-aggregate', 'changed-cell', 'changed-order',
                'changed-context-order', 'changed-walk', 'truncated-cells')
    for name in controls:
        damaged = copy.deepcopy(result)
        data = copy.deepcopy(rows)
        if name == 'missing-row':
            data.pop()
        elif name == 'duplicate-context':
            data[1]['context'] = data[0]['context']
        elif name == 'unknown-case':
            data[0]['case'] = 'unmeasured-unknown-case'
        elif name == 'changed-duration':
            data[256]['prefill_ns'] = str(int(data[256]['prefill_ns']) + 1000000)
        elif name == 'invalid-duration':
            data[0]['decode_ns'] = 'True'
        elif name == 'changed-sample-rate':
            data[0]['PP'] = str(float(data[0]['PP']) + 1)
        elif name == 'wrong-warmup':
            data[0]['measured'] = 'True'
        elif name == 'changed-aggregate':
            damaged['aggregate']['candidate']['PP'] += 1
        elif name == 'changed-cell':
            damaged['points'][127]['candidate']['PP'] += 1
        elif name == 'changed-order':
            damaged['pairs'][0]['PP_delta_percent'] += 1
        elif name == 'changed-context-order':
            damaged['context_orders'][127]['BA']['AR_delta_percent'] += 1
        elif name == 'changed-walk':
            damaged['walk_aggregates']['candidate-warmup']['PP'] += 1
        elif name == 'truncated-cells':
            damaged['points'].pop()
        try:
            publisher.check_metrics(damaged, data)
        except (AssertionError, ValueError, KeyError):
            refused.append(name)
        else:
            raise AssertionError('Corrupted publication accepted: ' + name)
    record = dict(passed=True, GPU_used=False, publication_performed=False,
                  scope='Metric publication checker only; historical R641 data, not R647 results',
                  historical_review_sha256=sha(review_path), historical_samples=768,
                  context_cells=128, measured_samples=512, warmup_samples=256,
                  corruption_controls_refused=refused,
                  publication_source_sha256=sha(H / 'publish-result.py'),
                  metric_source_sha256=sha(H / 'analyze-result.py'),
                  test_source_sha256=sha(Path(__file__)),
                  new_R647_performance_result=False, normal_default_changed=False)
    (H / 'publication-CPU-controls.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record))
