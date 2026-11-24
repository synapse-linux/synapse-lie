# SPDX-License-Identifier: MIT
"""Exercise the independent serialized-row checker on closed historical data."""
import copy
import csv
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
spec = importlib.util.spec_from_file_location('independent_rows', H / 'verify-publication.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
old = H.parent / 'r641-attention-wave-model256k'
plan = m.read(old / 'window-plan.json')
root = old / plan['label']
review_path = root / 'independent-review.json'
assert m.sha(review_path) == m.read(root / 'strong-closure.json')['artifact_hashes'][review_path.name]
receipt = m.read(R / 'docs/development/validation/qwen-attention-wave-model256k-r641-2026-10-31.json')
assert m.sha(old / 'result.json') == receipt['raw_result_sha256']
assert m.sha(old / 'samples.csv') in receipt['performance_files_sha256'].values()
review = m.read(review_path)
result = m.read(old / 'result.json')
# Only the order-record schema is adapted, with unchanged historical numbers.
result['context_orders'] = [dict(context=z['context'],
    AB={metric + '_delta_percent': z[metric + '_orders_delta_percent'][0] for metric in ['PP', 'AR']},
    BA={metric + '_delta_percent': z[metric + '_orders_delta_percent'][1] for metric in ['PP', 'AR']})
    for z in result['context_orders']]
with (old / 'samples.csv').open() as stream:
    samples = list(csv.DictReader(stream))
table = []
for point, order in zip(result['points'], result['context_orders'], strict=True):
    table.append('| ' + ' | '.join([str(point['context']),
        f"{point['control']['PP']:.6f}", f"{point['candidate']['PP']:.6f}", f"{point['PP_delta_percent']:+.6f}%",
        f"{order['AB']['PP_delta_percent']:+.6f}%", f"{order['BA']['PP_delta_percent']:+.6f}%",
        f"{point['control']['AR']:.6f}", f"{point['candidate']['AR']:.6f}", f"{point['AR_delta_percent']:+.6f}%",
        f"{order['AB']['AR_delta_percent']:+.6f}%", f"{order['BA']['AR_delta_percent']:+.6f}%"]) + ' |')
text = '\n'.join(table)
m.verify_rows(review, result, samples, text)
controls = []
for kind in ['missing-context', 'duplicate-context', 'swapped-orders', 'changed-cell',
             'removed-negative-sign', 'changed-duration', 'wrong-sample-flags', 'wrong-aggregate']:
    rows = copy.deepcopy(samples)
    lines = list(table)
    data = copy.deepcopy(result)
    if kind == 'missing-context': lines.pop()
    elif kind == 'duplicate-context': lines[1] = lines[0]
    elif kind == 'swapped-orders':
        cells = lines[-1].split('|'); cells[5], cells[6] = cells[6], cells[5]; lines[-1] = '|'.join(cells)
    elif kind == 'changed-cell':
        cells = lines[-1].split('|'); cells[2] = ' 0.000001 '; lines[-1] = '|'.join(cells)
    elif kind == 'removed-negative-sign':
        index = next(i for i, line in enumerate(lines) if '-0.' in line)
        lines[index] = lines[index].replace('-0.', '+0.', 1)
    elif kind == 'changed-duration': rows[-1]['prefill_ns'] = str(int(rows[-1]['prefill_ns']) + 1)
    elif kind == 'wrong-sample-flags': rows[0]['warmup'] = 'False'
    elif kind == 'wrong-aggregate': data['aggregate']['candidate']['PP'] += 1
    try:
        m.verify_rows(review, data, rows, '\n'.join(lines))
    except (AssertionError, ValueError, KeyError):
        controls.append(kind)
    else:
        raise AssertionError('Invalid publication accepted: ' + kind)
record = dict(passed=True, CPU_only=True, GPU_work=False, publication_performed=False,
    historical_R641_review_sha256=m.sha(review_path), historical_samples=768,
    serialized_context_rows=128, raw_integer_and_Fraction_checks=True,
    corruption_controls_refused=controls, verifier_sha256=m.sha(H / 'verify-publication.py'),
    new_R647_performance_result=False, normal_default_changed=False)
(H / 'independent-publication-CPU-controls.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record))
