# SPDX-License-Identifier: MIT
"""Prepare post-retirement reporting, preserving the qualified rate arithmetic."""
from pathlib import Path

H = Path(__file__).resolve().parent
old = H.parent / 'r416-hc-moe-rounded-sums-model256k'
source = (old / 'publish-result.py').read_text()


def change(a, b):
    global source
    assert a in source, a
    source = source.replace(a, b)


change('Publish full HC model evidence', 'Publish full four-query indexer model evidence')
change('row.update(OFF_fixed_HC_selected=False, ON_fixed_HC_selected=True)',
       "row.update(OFF_queries_per_group=2 if row['context']>=8192 else 1, ON_queries_per_group=4 if row['context']>=8192 else 1)")
change("sample['fixed_HC_candidate'] = sample.pop('carry_arm')",
       "sample['four_query_candidate'] = sample.pop('carry_arm')")
start = source.index('def profile_tables(')
end = source.index('\ndef build():', start)
source = source[:start] + '''def profile_tables(review, plan):
    chunks, totals, deltas = [], [], []
    profiles = review['profiles']
    assert len(profiles) == 6 and len(review['profile_ledgers']) == 3
    assert [p['depth'] for p in profiles] == [8192,8192,16384,16384,262144,262144]
    assert [p['candidate'] for p in profiles] == [False,True]*3
    for p in profiles:
        mark_calls = 48*(p['depth']//2048-1)
        reuse_calls = 48*(p['depth']//2048-3)
        assert p['target_calls'] == 2*mark_calls
        assert p['native_score_calls'] == 96
        assert p['two_query_score_calls'] == (0 if p['candidate'] else reuse_calls)
        assert p['four_query_score_calls'] == (reuse_calls if p['candidate'] else 0)
        assert p['carry_score_calls'] == reuse_calls
        assert p['native_mark_calls'] == mark_calls
        durations = p['target_durations_ns']
        arm_score = plan['candidate_score'] if p['candidate'] else plan['control_score']
        assert set(durations) == {plan['native_score'],arm_score,plan['native_mark']}
        assert sum(durations.values()) == p['target_ns']
        assert sum(c['target_ns'] for c in p['chunks']) == p['target_ns']
        assert sum(c['two_query_calls'] for c in p['chunks']) == p['two_query_score_calls']
        assert sum(c['four_query_calls'] for c in p['chunks']) == p['four_query_score_calls']
        for c in p['chunks']:
            selected = c['frontier'] >= 8192
            calls = 0 if c['frontier']==2048 else 48
            assert c['carry_selected'] is selected and c['mark_calls'] == calls
            assert c['native_calls'] == (0 if selected else calls)
            assert c['two_query_calls'] == (calls if selected and not p['candidate'] else 0)
            assert c['four_query_calls'] == (calls if selected and p['candidate'] else 0)
            chunks.append(dict(case=p['case'],profile_depth=p['depth'],frontier=c['frontier'],
                four_query_candidate=p['candidate'],queries_per_group=(4 if p['candidate'] else 2) if selected else 1,
                native_score_calls=c['native_calls'],two_query_calls=c['two_query_calls'],
                four_query_calls=c['four_query_calls'],mark_calls=c['mark_calls'],
                complete_score_mark_ns=c['target_ns'],
                normalized_target_geometry_sha256=hashlib.sha256(json.dumps(c['target_geometry'],separators=(',',':')).encode()).hexdigest(),
                normalized_all_kernel_geometry_sha256=hashlib.sha256(json.dumps(c['normalized_all_kernel_geometry'],separators=(',',':')).encode()).hexdigest()))
        totals.append(dict(case=p['case'],depth=p['depth'],four_query_candidate=p['candidate'],
            complete_score_mark_ns=p['target_ns'],complete_score_mark_calls=p['target_calls'],
            native_score_calls=p['native_score_calls'],two_query_calls=p['two_query_score_calls'],
            four_query_calls=p['four_query_score_calls'],mark_calls=p['native_mark_calls'],
            native_score_ns=durations.get(plan['native_score'],0),
            two_query_score_ns=durations.get(plan['control_score'],0),
            four_query_score_ns=durations.get(plan['candidate_score'],0),
            native_mark_ns=durations.get(plan['native_mark'],0),**p['prefill']))
    assert len(chunks) == 280
    profile = module('frozen_four_query_profile_analysis',H/'profile-review.py')
    for index,ledger in zip((0,2,4),review['profile_ledgers'],strict=True):
        assert ledger == profile.compare_profiles(profiles[index],profiles[index+1])
        assert ledger['complete_operator'] and ledger['closure_residual_ns']==0
        for name,value in ledger['kernel_delta_ns'].items():
            deltas.append(dict(depth=ledger['depth'],entry=name,delta_ns=value))
        for name,value in ledger['interval_deltas_ns'].items():
            deltas.append(dict(depth=ledger['depth'],entry=name,delta_ns=value))
        deltas.append(dict(depth=ledger['depth'],entry='closure_residual_ns',delta_ns=0))
    return chunks,totals,deltas

''' + source[end:]
change('predecessor_R414_closed_verified', 'predecessor_R419_closed_verified')
change('publication-thermal-final', 'publication-thermal')
change("review['actual_HC_replacement_launches_verified']", "review['actual_four_query_indexer_launches_verified']")
change("review['unchanged_indexer_carry_and_mark_verified']", "review['unchanged_native_mark_verified'] and review['unchanged_other_dispatch_geometry_verified']")
change("stem = 'HC-MOE-ROUNDED-SUMS-MODEL256K'", "stem = 'INDEXER-QUERY-REUSE4-MODEL256K'")
change('# Shared fixed-width HC through 256K — R416', '# Shared four-query indexer through 256K — R421')
change('R406 normal control versus R415 normal HC candidate; no HC or indexer override.',
       'R406 normal two-query control versus R420 normal four-query candidate; no overrides.')
change('Only the qualified HC function changes. Both arms retain the same early IQ2/',
       'Only indexer query reuse changes. Both arms retain native HC and the same early IQ2/')
change('native-late policy and indexer carry from8K. No new precision reduction.',
       'native-late policy; two/four-query reuse applies from8K. No new precision reduction.')
change('All46 HC calls per chunk select the expected function and exact loaded module.',
       'All48 sparse score/mark pairs per chunk select the expected functions and exact loaded module.')
change('Other normalized counts/geometry and indexer/IQ2 routes remain identical.',
       'All unrelated counts/geometry, native mark and HC/IQ2 routes remain identical.')
change('| Depth | HC delta ms | Other kernels delta ms | Overlap delta ms | Gap delta ms | Span delta ms |',
       '| Depth | Score+mark delta ms | Other kernels delta ms | Overlap delta ms | Gap delta ms | Span delta ms |')
change("['HC complete residual/norm/next-injection']", "['Indexer complete score+mark']")
change('qwen-hc-moe-rounded-sums-model256k-2026-10-26.json', 'qwen-indexer-query-reuse4-model256k-2026-10-26.json')
change('synapse-lie.qwen-hc-rounded-model256k-result.v1', 'synapse-lie.qwen-indexer-query-reuse4-model256k-result.v1')
change('actual_HC_launches_verified=True', 'actual_four_query_launches_verified=True, unchanged_other_geometry_verified=True')
change('unchanged_indexer_carry_policy=True', 'unchanged_indexer_selection_envelope=True, unchanged_native_mark=True')
target = H/'publish-result.py'
assert not target.exists()
target.write_text(source)

test = (old/'test-publication.py').read_text()
test = test.replace('R416 reporting','R421 reporting').replace('HC_publication','four_query_publication').replace('HC_frozen_profile','four_query_profile').replace('HC_frozen_review','four_query_review')
test = test.replace("all(x['native_HC_ns'] + x['fixed_HC_ns'] == x['complete_HC_ns'] for x in totals)",
    "all(x['native_score_ns']+x['two_query_score_ns']+x['four_query_score_ns']+x['native_mark_ns']==x['complete_score_mark_ns'] for x in totals)")
test = test.replace("('missing native HC', lambda q: q['profiles'][0].__setitem__('native_hc_calls', 183))",
    "('missing two-query score', lambda q: q['profiles'][0].__setitem__('two_query_score_calls',47))")
test = test.replace("('missing candidate HC', lambda q: q['profiles'][5].__setitem__('candidate_hc_calls', 5887))",
    "('missing four-query score', lambda q: q['profiles'][5].__setitem__('four_query_score_calls',5999))")
test = test.replace('synthetic_HC_profile_chunks=280','synthetic_indexer_profile_chunks=280').replace('complete_HC_operator_accounted=True','complete_score_mark_accounted=True')
assert 'native_hc_calls' not in test and 'candidate_hc_calls' not in test
target = H/'test-publication.py'
assert not target.exists()
target.write_text(test)
print('Prepared offline publication and rejecting method checks; no frozen runtime source changed.')
