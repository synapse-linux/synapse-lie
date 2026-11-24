# SPDX-License-Identifier: MIT
"""Derive the normal two/four-query model method without GPU execution."""
from pathlib import Path
import json

H = Path(__file__).resolve().parent
E = H.parent
OLD = E / 'r416-hc-moe-rounded-sums-model256k'
PAIR = E / 'r407-indexer-carry-normal256k'
OLD_LABEL = 'lie-q2-hc-moe-rounded-sums-model256k-20261026-r416'
LABEL = 'lie-q2-indexer-query-reuse4-model256k-20261026-r421'
SCHEMA = 'synapse-lie.indexer-query-reuse4-model256k.v1'


def save(name, text):
    with (H / name).open('x') as stream:
        stream.write(text)


def replace(text, old, new):
    assert text.count(old) == 1, (old, text.count(old))
    return text.replace(old, new)


def main():
    for name in ('window_progress.py', 'storage-inspect.py', 'walk-review.py', 'core-case.py',
                 'drive-window.py', 'replay.py', 'run-CPU-method.py'):
        source = (OLD / name).read_text().replace(OLD_LABEL, LABEL).replace(OLD.name, H.name)
        save(name, source)
    for dest, origin in [('launch-window.py', 'launch-window.py'), ('observe.py', 'observe-strict.py'),
                         ('external-check.py', 'external-check.py'), ('collect.py', 'collect-strict.py')]:
        source = (OLD / origin).read_text().replace(OLD_LABEL, LABEL).replace(OLD.name, H.name)
        source = source.replace('ConnectTimeout=30', 'ConnectTimeout=15')
        save(dest, source)
    source = (OLD / 'window-runner.py').read_text().replace(OLD_LABEL, LABEL)
    source = source.replace('synapse-lie.hc-rounded-model256k.v1', SCHEMA)
    source = replace(source, 'def validate_scope(p,root):', 'def validate_scope(p,root,*,method_only=False):')
    source = replace(source,
        "p['hc_calls_per_chunk']!=46 or p['hc_geometry']!=[256,1,1,524288,1,1] or",
        "p['query_reuse_by_arm']!={'OFF':2,'ON':4} or p['control_score']==p['candidate_score'] or")
    at = source.index('\ndef main():')
    source = source[:at] + '''
    if not method_only and (p.get('method_only_draft') is not False or
                            p.get('predecessor_R419_closed_verified') is not True):
        raise RuntimeError('unfrozen indexer method/predecessor')
''' + source[at:]
    source = source.replace('rounded HC', 'indexer query reuse').replace('HC order', 'indexer order').replace('automatic HC geometry', 'automatic indexer geometry')
    save('window-runner.py', source)
    source = (OLD / 'review.py').read_text().replace('synapse-lie.hc-rounded-model256k.v1', SCHEMA)
    source = replace(source,
        " assert b['passed'] and b['candidate_function_and_metadata_exact_R414']\n assert b['unchanged_native_HC_function_count']==23 and b['unchanged_other_GPU_images']==34",
        " assert b['passed'] and b['two_query_function_and_metadata_exact_R406']\n assert b['four_query_function_and_metadata_exact_R419'] and b['unchanged_other_GPU_images']==34\n assert b['shared_C17_launch_geometry'] and b['shared_arithmetic_body']")
    source = replace(source,
        " assert p['hc_calls_per_chunk']==46 and p['hc_geometry']==[256,1,1,524288,1,1]",
        " assert p['query_reuse_by_arm']=={'OFF':2,'ON':4}\n assert p['control_score']==b['control_score'] and p['candidate_score']==b['candidate_score']")
    source = source.replace('actual_HC_replacement_launches_verified=True,unchanged_indexer_carry_and_mark_verified=True',
        'actual_four_query_indexer_launches_verified=True,unchanged_native_mark_verified=True,unchanged_other_dispatch_geometry_verified=True')
    save('review.py', source)

    source = (PAIR / 'profile-review.py').read_text()
    source = replace(source,
        "    feature, old_iq2 = plan['feature_iq2_kernel'], plan['native_iq2_kernel']\n    assert len({native, carry, mark, feature, old_iq2}) == 5",
        "    two = plan['control_score']\n    feature, old_iq2 = plan['feature_iq2_kernel'], plan['native_iq2_kernel']\n    assert len({native,two,carry,mark,feature,old_iq2})==6")
    source = source.replace('in (carry, feature) for', 'in (two, carry, feature) for')
    source = replace(source, '        selected = candidate and frontier >= 8192',
        '        selected = frontier >= 8192')
    source = replace(source,
        "        assert counts[carry] == (calls if selected else 0)",
        "        assert counts[carry] == (calls if selected and candidate else 0)\n        assert counts[two] == (calls if selected and not candidate else 0)")
    source = replace(source, '        scorer = carry if selected else native',
        '        scorer = (carry if candidate else two) if selected else native')
    source = replace(source,
        '(256 if selected else 512) * 256',
        '((128 if candidate else 256) if selected else 512) * 256')
    source = source.replace('Carry pairs two rows.', 'Selected reuse is two or four rows.')
    source = replace(source, '            assert normalized_counts.pop(carry) == calls',
        '            assert normalized_counts.pop(scorer) == calls')
    source = replace(source, '        normalized.update(normalized_counts)', '''        normalized.update(normalized_counts)
        geometry_counts = collections.Counter()
        for _, _, event in rows:
            name, shape = event['Kernel_Name'], geometry(event)
            if name == scorer:
                name, shape = native, [256,1,1,512*256,257,1]
            geometry_counts[(name,tuple(shape))] += 1
        complete_geometry = [[name,*shape,count] for (name,shape),count in sorted(geometry_counts.items())]''')
    source = replace(source, 'native_calls=counts[native], carry_calls=counts[carry],',
        'native_calls=counts[native], carry_calls=counts[scorer] if selected else 0,\n                           two_query_calls=counts[two], four_query_calls=counts[carry],')
    source = replace(source, '                           target_geometry=normalized_geometry,',
        '                           target_geometry=normalized_geometry,\n                           normalized_all_kernel_geometry=complete_geometry,')
    source = replace(source, "                actual_carry_launch_verified=candidate and depth >= 8192,",
        "                actual_carry_launch_verified=depth >= 8192,\n                two_query_score_calls=sum(proof['two_query_calls'] for proof in proofs),\n                four_query_score_calls=sum(proof['four_query_calls'] for proof in proofs),\n                actual_four_query_launch_verified=candidate and depth>=8192,")
    source = replace(source, "        assert old['target_geometry'] == new['target_geometry']",
        "        assert old['target_geometry'] == new['target_geometry']\n        assert old['normalized_all_kernel_geometry'] == new['normalized_all_kernel_geometry'], 'Unrelated kernel launch geometry changed'")
    source = source.replace('Current carry/native complete-operator trace oracle',
        'Normal two/four-query complete-operator trace oracle with all-kernel geometry')
    save('profile-review.py', source)
    print(json.dumps(dict(CPU_only=True, GPU_used=False, created=len(list(H.glob('*.py'))))))


if __name__ == '__main__':
    main()
