# SPDX-License-Identifier: MIT
"""Check the real full-context arithmetic on closed historical raw samples."""
import copy
import csv
import hashlib
import json
import math
import tempfile
from fractions import Fraction
from pathlib import Path

H = Path(__file__).resolve().parent
E = H.parent
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
source = (H / 'analyze-result.py').read_text()
start = source.index('samples=[];metrics={}')
end = source.index("for profile in review['profiles']:")
body = source[start:end]
guard = " assert run['policy']['actual_image_roles']==['parent','candidate','carry'] and run['policy']['private_OFF_module_residency_proven']\n"
assert body.count(guard) == 1
# Metrics-only fixture: module evidence remains required in the actual script.
body = body.replace(guard, '')
old = E / 'r641-attention-wave-model256k'
p = read(old / 'window-plan.json')
root = old / p['label']
file = root / 'independent-review.json'
assert sha(file) == read(root / 'strong-closure.json')['artifact_hashes'][file.name]
review = read(file)
runs = review['runs']
assert review['passed'] and len(runs) == 6
with tempfile.TemporaryDirectory() as directory:
    target = Path(directory)

    def execute(data):
        namespace = dict(runs=data, review=review, p=p, H=target, csv=csv, math=math)
        exec(compile(body, '<actual-full-context-arithmetic>', 'exec'), namespace)
        return namespace

    result = execute(copy.deepcopy(runs))
    data = (target / 'samples.csv').read_bytes()
    assert data.count(b'\n') == 769 and b'\r' not in data
    with (target / 'samples.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 768 and sum(x['measured'] == 'True' for x in rows) == 512
    assert len({(x['case'], int(x['context'])) for x in rows}) == 768
    for row in rows:
        run = next(x for x in runs if x['case'] == row['case'])
        point = next(x for x in run['points'] if x['context'] == int(row['context']))
        for metric, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
            assert int(row[key]) == point[key]
            assert float(row[metric]) == float(Fraction(tokens * 10**9, point[key]))
    assert len(result['context_orders']) == 128 and len(result['pairs']) == 2
    for i, row in enumerate(result['context_orders']):
        assert row['context'] == p['depths'][i]
        for suffix, order in [('a', 'AB'), ('b', 'BA')]:
            a = next(x for x in runs if x['case'] == 'control-' + suffix)['points'][i]
            b = next(x for x in runs if x['case'] == 'candidate-' + suffix)['points'][i]
            for metric, key in [('PP', 'prefill_ns'), ('AR', 'decode_ns')]:
                assert row[order][metric + '_delta_percent'] == (a[key] / b[key] - 1) * 100
    controls = []
    for kind in ['missing-frontier', 'duplicate-frontier', 'zero-time', 'negative-time',
                 'boolean-time', 'float-time', 'nonfinite-time', 'wrong-arm',
                 'wrong-warmup', 'wrong-measured', 'reordered-cases', 'duplicate-case']:
        damaged = copy.deepcopy(runs)
        if kind == 'missing-frontier': damaged[0]['points'].pop()
        elif kind == 'duplicate-frontier': damaged[0]['points'][1]['context'] = 2048
        elif kind == 'zero-time': damaged[2]['points'][0]['prefill_ns'] = 0
        elif kind == 'negative-time': damaged[2]['points'][0]['decode_ns'] = -1
        elif kind == 'boolean-time': damaged[2]['points'][0]['prefill_ns'] = True
        elif kind == 'float-time': damaged[2]['points'][0]['prefill_ns'] = 1.0
        elif kind == 'nonfinite-time': damaged[2]['points'][0]['prefill_ns'] = float('inf')
        elif kind == 'wrong-arm': damaged[0]['candidate'] = True
        elif kind == 'wrong-warmup': damaged[0]['predeclared_process_warmup'] = False
        elif kind == 'wrong-measured': damaged[0]['performance_assessed'] = True
        elif kind == 'reordered-cases': damaged.reverse()
        elif kind == 'duplicate-case': damaged[3]['case'] = 'control-a'
        try:
            execute(damaged)
        except (AssertionError, ValueError, TypeError, ZeroDivisionError, StopIteration):
            controls.append(kind)
        else:
            raise AssertionError('Corrupted report input accepted: ' + kind)
    record = dict(passed=True, GPU_used=False, postprocessing_only=True,
                  actual_postprocessor_sha256=sha(H / 'analyze-result.py'),
                  reference_review_sha256=sha(file), actual_historical_samples_checked=768,
                  matched_cells_checked=128, all_CSV_samples_and_order_signs_checked=True,
                  negative_controls=controls, historical_times_not_current_results=True,
                  new_R647_performance_result=False,
                  scope='Actual arithmetic/CSV only; the real script still requires current closure, module and launch evidence')
    (H / 'postprocess-CPU-controls.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record))
