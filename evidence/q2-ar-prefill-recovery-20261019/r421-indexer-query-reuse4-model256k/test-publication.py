# SPDX-License-Identifier: MIT
"""Check R421 reporting against retained rates and explicit CPU-only ledgers."""
import ast
import copy
import csv
import importlib.util
import json
import tempfile
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


pub = module('four_query_publication', H / 'publish-result.py')
profile = module('four_query_profile', H / 'profile-review.py')
reviewer = module('four_query_review', H / 'review.py')
p = pub.load(H / 'window-plan.json')
prior = H.parent / 'r407-indexer-carry-normal256k'
receipt = pub.load(R / 'docs/development/validation/qwen-indexer-carry-normal256k-2026-10-26.json')
run = prior / receipt['label']
strong = pub.load(run / 'strong-closure.json')
assert pub.sha(run / 'strong-closure.json') == receipt['strong_sha256']
assert pub.sha(run / 'independent-review.json') == strong['artifact_hashes']['independent-review.json']
review = pub.load(run / 'independent-review.json')
rows, samples = pub.throughput_tables(review)
table_path = Path(receipt['report']).with_suffix('.csv')
assert pub.sha(R / table_path) == receipt['published_sha256'][str(table_path)]
with (R / table_path).open() as stream:
    saved = list(csv.DictReader(stream))
assert len(saved) == len(rows) == 128 and len(samples) == 768
for actual, expected in zip(rows, saved, strict=True):
    for key in ('OFF_PP_tps', 'ON_PP_tps', 'OFF_AR_tps', 'ON_AR_tps',
                'PP_delta_percent', 'AR_delta_percent', 'PP_positive_pairs', 'AR_positive_pairs',
                'OFF_PP_min', 'OFF_PP_max', 'ON_PP_min', 'ON_PP_max',
                'OFF_AR_min', 'OFF_AR_max', 'ON_AR_min', 'ON_AR_max'):
        assert actual[key] == float(expected[key]), (actual['context'], key)

rejects = []


def reject(label, call):
    try:
        call()
    except (AssertionError, KeyError, ValueError):
        rejects.append(label)
    else:
        raise AssertionError('Accepted ' + label)


bad = copy.deepcopy(review)
bad['runs'][2]['points'][0]['prefill_ns'] *= 2
reject('changed raw duration', lambda: pub.throughput_tables(bad))
bad = copy.deepcopy(review)
bad['runs'][0]['points'][0]['pp_tps'] *= 2
reject('stale saved warmup rate', lambda: pub.throughput_tables(bad))
bad = copy.deepcopy(review)
bad['points'][0]['PP_positive_pairs'] = -1
reject('changed signs', lambda: pub.throughput_tables(bad))
bad = copy.deepcopy(review)
bad['runs'][0]['points'].pop()
reject('lost warmup sample', lambda: pub.throughput_tables(bad))
bad = copy.deepcopy(review)
bad['runs'][2]['points'].pop()
reject('partial aggregate', lambda: pub.aggregate(bad))

# Independent closed-form check: 2048 tokens /2s control, /1s candidate;
# 128 tokens /2s in both decode arms. These are synthetic CPU records.
known = copy.deepcopy(review)
for case in known['runs']:
    for point in case['points']:
        point['prefill_ns'] = 1_000_000_000 if case['candidate'] else 2_000_000_000
        point['decode_ns'] = 2_000_000_000
        point['pp_tps'] = 2048.0 if case['candidate'] else 1024.0
        point['tg_tps'] = 64.0
known['points'] = reviewer.rates(known['runs'])
synthetic_rows, _ = pub.throughput_tables(known)
assert all(x['PP_delta_percent'] == 100 and x['AR_delta_percent'] == 0 for x in synthetic_rows)
overall = pub.aggregate(known)
assert overall['PP']['control_tps'] == 1024 and overall['PP']['candidate_tps'] == 2048
assert overall['PP']['delta_percent'] == 100 and overall['PP']['paired_delta_percent'] == [100, 100]
assert overall['AR']['control_tps'] == overall['AR']['candidate_tps'] == 64
assert overall['AR']['delta_percent'] == 0

node = next(n for n in ast.parse((H / 'test-profile-method.py').read_text()).body
            if isinstance(n, ast.FunctionDef) and n.name == 'fixture')
scope = {'p': p}
exec(compile(ast.Module(body=[node], type_ignores=[]), 'CPU-only-profile-fixture', 'exec'), scope)
profiles = []
with tempfile.TemporaryDirectory(prefix='hc-publication-', dir=H) as temporary:
    for depth in (8192, 16384, 262144):
        for candidate in (False, True):
            trace = scope['fixture'](depth, candidate)
            path = Path(temporary) / ('trace-' + str(depth) + '-' + str(candidate) + '.csv')
            with path.open('w') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(trace[0]))
                writer.writeheader()
                writer.writerows(trace)
            proof = profile.trace_check(path, candidate, p, depth)
            proof['case'] = ('candidate' if candidate else 'control') + '-' + str(depth)
            profiles.append(proof)
    diagnostic = dict(profiles=profiles, profile_ledgers=[profile.compare_profiles(profiles[i], profiles[i + 1]) for i in (0, 2, 4)])
    chunks, totals, ledgers = pub.profile_tables(diagnostic, p)
    assert len(chunks) == 280 and len(totals) == 6 and ledgers
    assert all(x['native_score_ns']+x['two_query_score_ns']+x['four_query_score_ns']+x['native_mark_ns']==x['complete_score_mark_ns'] for x in totals)
    for label, mutate in [
        ('missing two-query score', lambda q: q['profiles'][0].__setitem__('two_query_score_calls',47)),
        ('missing four-query score', lambda q: q['profiles'][5].__setitem__('four_query_score_calls',5999)),
        ('omitted mark', lambda q: q['profiles'][5].__setitem__('native_mark_calls', 6095)),
        ('changed carry policy', lambda q: q['profiles'][1].__setitem__('carry_score_calls', 0)),
        ('incomplete interval ledger', lambda q: q['profile_ledgers'][2].__setitem__('closure_residual_ns', 1)),
        ('changed other-kernel ledger', lambda q: q['profile_ledgers'][2]['kernel_delta_ns'].__setitem__('foreign', 1)),
    ]:
        bad = copy.deepcopy(diagnostic)
        mutate(bad)
        reject(label, lambda: pub.profile_tables(bad, p))
    output = Path(temporary) / 'table.csv'
    pub.base.write_csv(output, rows)
    with output.open() as stream:
        assert len(list(csv.DictReader(stream))) == 128

result = dict(passed=True, GPU_used=False, new_performance_result=False,
    saved_R407_rate_cells_exact=128, saved_R407_samples=768,
    saved_R407_review_sha256=pub.sha(run / 'independent-review.json'),
    saved_R407_csv_sha256=pub.sha(R / table_path), synthetic_indexer_profile_chunks=280,
    complete_score_mark_accounted=True, independent_closed_form_aggregate_checked=True,
    negative_controls=rejects,
    source_sha256={name: pub.sha(H / name) for name in ('publish-result.py', 'test-publication.py', 'profile-review.py')},
    reused_R407_arithmetic_source_sha256=pub.sha(pub.prior_pub))
(H / 'publication-method.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
