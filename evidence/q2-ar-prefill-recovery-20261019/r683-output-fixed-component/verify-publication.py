# SPDX-License-Identifier: MIT
"""Check published numbers against every raw sample and unchanged frozen inputs."""
import csv
from decimal import Decimal, localcontext
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
p = read(H / 'window-plan.json')
r = H / p['label']
result = read(H / 'result.json')
assert result == read(R / 'docs/development/validation/qwen-output-fixed-r683-2026-10-31.json')
assert result['passed'] and not result['model_PP_TG_measured'] and not result['normal_default_changed']
assert read(H / 'publication-corrected-thermal/result.json')['exit_code'] == 0
assert result['plan_sha256'] == sha(r / 'plan.json') == sha(H / 'window-plan.json')
for group in ['source_sha256', 'analysis_source_sha256']:
    for name, digest in p[group].items():
        assert sha(R / name) == digest, name
for name, path in p['local_inputs'].items():
    assert sha(R / path) == p['staged_sha256'][name], name
assert read(H / 'verification.json')['artifact_hashes_verified'] == 76
assert read(H / 'external-check.json')['passed']
assert read(H / 'remote-full-array-replay.json')['identical_to_frozen_review']
samples = list(csv.DictReader((D / 'OUTPUT-FIXED-R683-SAMPLES.csv').open()))
orders = list(csv.DictReader((D / 'OUTPUT-FIXED-R683-ORDERS.csv').open()))
assert len(samples) == 42 and len(orders) == 6
with localcontext() as context:
    context.prec = 45
    for c in result['comparisons']:
        raw = [json.loads(line) for line in (r / c['comparison'] / 'fixture.jsonl').read_text().splitlines()]
        raw = [x for x in raw if 'timing_round' in x]
        saved = [x for x in samples if x['comparison'] == c['comparison']]
        assert len(raw) == len(saved) == 14
        for x, y in zip(raw, saved, strict=True):
            assert x['timing_round'] == int(y['round'])
            assert x['warmup'] == (y['warmup'] == 'True')
            assert x['first'] == (0 if y['order'] == 'AB' else 1)
            assert Decimal(str(x['native_ms'])) == Decimal(y['native_total_ms'])
            assert Decimal(str(x['candidate_ms'])) == Decimal(y['candidate_total_ms'])
            assert x['calls'] == int(y['calls']) == 48
            assert x['conditioning_calls'] == int(y['conditioning_calls']) == 192
        selected = raw[2:]
        a, b = [sum(Decimal(str(x[k])) for x in selected) / Decimal(576)
                for k in ('native_ms', 'candidate_ms')]
        delta = (b / a - 1) * 100
        assert abs(delta - Decimal(str(c['latency_delta_percent']))) < Decimal('1e-12')
        assert c['improving_pairs'] == sum(x['candidate_ms'] < x['native_ms'] for x in selected)
        for first in (0, 1):
            selected = [x for x in raw[2:] if x['first'] == first]
            a, b = [sum(Decimal(str(x[k])) for x in selected) / Decimal(288)
                    for k in ('native_ms', 'candidate_ms')]
            order = next(x for x in orders if x['comparison'] == c['comparison'] and x['order'] == ('AB' if first == 0 else 'BA'))
            assert abs((b / a - 1) * 100 - Decimal(order['latency_delta_percent'])) < Decimal('1e-12')
normal = read(E / 'r654-ssm-grid4-normal-preparation/build-receipt.json')
for pin in [*normal['binaries'].values(), *normal['archives'].values()]:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
current = read(E / 'CURRENT.json')
assert current['latest_release']['release_sha256'] == result['release_sha256']
assert current['latest_operator_qualification']['label'] == 'R683'
assert 'R683 exact-shape output GPU' in (D / 'LATEST-EXPERIMENT-TESTS.md').read_text()
proof = dict(passed=True, GPU_used=False, all_frozen_sources_unchanged=True,
    published_samples=42, published_order_strata=6, decimal_rate_recomputation=True,
    normal_R654_artifacts_unchanged=True, actual_model_PP_TG_claimed=False,
    next_shared_model_gate_pending=True, goal_complete=False)
(H / 'publication-verification.json').write_text(json.dumps(proof, indent=2) + '\n')
print(json.dumps(proof))
