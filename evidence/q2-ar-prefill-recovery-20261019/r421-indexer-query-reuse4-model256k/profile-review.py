# SPDX-License-Identifier: MIT
"""Normal two/four-query complete-operator trace oracle with all-kernel geometry; never a throughput test."""
import collections
import csv
import hashlib
from pathlib import Path


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def totals(rows):
    assert rows
    total = sum(end - start for start, end, _ in rows)
    union = 0
    latest = None
    for start, end in sorted((start, end) for start, end, _ in rows):
        if latest is None or start > latest:
            union += end - start
            latest = end
        elif end > latest:
            union += end - latest
            latest = end
    span = max(end for _, end, _ in rows) - min(start for start, _, _ in rows)
    assert 0 < union <= total and span >= union
    return dict(kernel_ns=total, union_ns=union, span_ns=span,
                gap_ns=span - union, overlap_ns=total - union)


def duration_map(rows):
    result = collections.Counter()
    for start, end, row in rows:
        result[row['Kernel_Name']] += end - start
    return dict(result)


def geometry(row):
    return [int(row[key]) for key in ('Workgroup_Size_X', 'Workgroup_Size_Y',
            'Workgroup_Size_Z', 'Grid_Size_X', 'Grid_Size_Y', 'Grid_Size_Z')]


def trace_check(path, candidate, plan, depth):
    assert type(candidate) is bool
    assert type(depth) is int and 2048 <= depth <= 262144 and depth % 2048 == 0
    native, carry, mark = (plan[key] for key in ('native_score', 'candidate_score', 'native_mark'))
    two = plan['control_score']
    feature, old_iq2 = plan['feature_iq2_kernel'], plan['native_iq2_kernel']
    assert len({native,two,carry,mark,feature,old_iq2})==6
    events, seen = [], set()
    with Path(path).open() as stream:
        for row in csv.DictReader(stream):
            key = row['Agent_Id'], row['Dispatch_Id']
            assert key not in seen, 'Duplicate dispatch identity'
            seen.add(key)
            start, end = int(row['Start_Timestamp']), int(row['End_Timestamp'])
            assert 0 <= start < end and row['Kernel_Name']
            events.append((start, end, row))
    chunks, decode, phase, decode_embeds = [], [], None, 0
    for start, end, row in sorted(events, key=lambda event: (event[0], event[1])):
        if '::EmbedKernel(' in row['Kernel_Name']:
            grid = int(row['Grid_Size_X'])
            assert grid % 256 == 0
            if grid // 256 == 2048:
                assert phase != 'decode'
                chunks.append([])
                phase = 'prefill'
            else:
                assert grid // 256 == 1 and len(chunks) == depth // 2048
                phase = 'decode'
                decode_embeds += 1
        if phase == 'prefill':
            chunks[-1].append((start, end, row))
        elif phase == 'decode':
            decode.append((start, end, row))
    assert len(chunks) == depth // 2048 and decode_embeds == 1 and decode
    assert not any(row['Kernel_Name'] in (two, carry, feature) for _, _, row in decode), 'Prefill variant entered decode'

    proofs, target, normalized = [], [], collections.Counter()
    for index, rows in enumerate(chunks):
        frontier = 2048 * (index + 1)
        selected = frontier >= 8192
        calls = 0 if index == 0 else 48
        counts = collections.Counter(row['Kernel_Name'] for _, _, row in rows)
        assert counts[carry] == (calls if selected and candidate else 0)
        assert counts[two] == (calls if selected and not candidate else 0)
        assert counts[native] == (0 if selected else calls)
        assert counts[mark] == calls
        feature_selected = frontier <= 8192
        assert counts[feature] == (48 if feature_selected else 0)
        assert counts[old_iq2] == (0 if feature_selected else 48), 'Qualified early/native-late IQ2 dispatch changed'
        scorer = (carry if candidate else two) if selected else native
        chains, normalized_geometry = [], []
        for i, (start, end, row) in enumerate(rows):
            if row['Kernel_Name'] != scorer:
                continue
            chain = rows[i:i + 2]
            assert len(chain) == 2 and chain[1][2]['Kernel_Name'] == mark
            # C17 plan: rows=512, max_blocks=65600, block=256. Selected reuse is two or four rows.
            assert geometry(row) == [256, 1, 1, ((128 if candidate else 256) if selected else 512) * 256, 257, 1]
            assert geometry(chain[1][2]) == [256, 1, 1, 512 * 256, 1, 1]
            normalized_geometry.append([256, 1, 1, 512 * 256, 257, 1])
            chains.append(dict(dispatch_ids=[event[2]['Dispatch_Id'] for event in chain],
                               kernel_ns=sum(b - a for a, b, _ in chain)))
            target.extend(chain)
        assert len(chains) == calls
        normalized_counts = counts.copy()
        if selected:
            assert normalized_counts.pop(scorer) == calls
            normalized_counts[native] = calls
        normalized.update(normalized_counts)
        geometry_counts = collections.Counter()
        for _, _, event in rows:
            name, shape = event['Kernel_Name'], geometry(event)
            if name == scorer:
                name, shape = native, [256,1,1,512*256,257,1]
            geometry_counts[(name,tuple(shape))] += 1
        complete_geometry = [[name,*shape,count] for (name,shape),count in sorted(geometry_counts.items())]
        proofs.append(dict(frontier=frontier, carry_selected=selected,
                           native_calls=counts[native], carry_calls=counts[scorer] if selected else 0,
                           two_query_calls=counts[two], four_query_calls=counts[carry],
                           mark_calls=counts[mark], target_chains=chains,
                           normalized_prefill_counts=dict(normalized_counts),
                           target_geometry=normalized_geometry,
                           normalized_all_kernel_geometry=complete_geometry,
                           target_ns=sum(chain['kernel_ns'] for chain in chains)))
    prefill = [event for chunk in chunks for event in chunk]
    return dict(path=str(path), sha256=sha(path), depth=depth, candidate=candidate,
                chunks=proofs, actual_prefill_chunks=len(chunks),
                normalized_prefill_counts=dict(normalized),
                prefill_counts=dict(collections.Counter(row['Kernel_Name'] for _, _, row in prefill)),
                decode_counts=dict(collections.Counter(row['Kernel_Name'] for _, _, row in decode)),
                prefill_durations_ns=duration_map(prefill), target_durations_ns=duration_map(target),
                target_ns=sum(end - start for start, end, _ in target), target_calls=len(target),
                native_score_calls=sum(proof['native_calls'] for proof in proofs),
                carry_score_calls=sum(proof['carry_calls'] for proof in proofs),
                native_mark_calls=sum(proof['mark_calls'] for proof in proofs),
                prefill=totals(prefill), decode=totals(decode),
                actual_carry_launch_verified=depth >= 8192,
                two_query_score_calls=sum(proof['two_query_calls'] for proof in proofs),
                four_query_score_calls=sum(proof['four_query_calls'] for proof in proofs),
                actual_four_query_launch_verified=candidate and depth>=8192,
                qualified_IQ2_context_policy_preserved=True, performance_assessed=False)


def compare_profiles(control, candidate):
    assert not control['candidate'] and candidate['candidate']
    assert control['depth'] == candidate['depth'] and control['depth'] >= 8192
    assert control['normalized_prefill_counts'] == candidate['normalized_prefill_counts']
    assert control['decode_counts'] == candidate['decode_counts']
    for old, new in zip(control['chunks'], candidate['chunks'], strict=True):
        assert old['frontier'] == new['frontier']
        assert old['normalized_prefill_counts'] == new['normalized_prefill_counts']
        assert old['target_geometry'] == new['target_geometry']
        assert old['normalized_all_kernel_geometry'] == new['normalized_all_kernel_geometry'], 'Unrelated kernel launch geometry changed'
    by_arm = []
    for profile in (control, candidate):
        values = dict(profile['prefill_durations_ns'])
        for name, value in profile['target_durations_ns'].items():
            assert values[name] >= value
            values[name] -= value
        values = {name: value for name, value in values.items() if value}
        values['Indexer complete score+mark'] = profile['target_ns']
        by_arm.append(values)
    delta = {name: by_arm[1].get(name, 0) - by_arm[0].get(name, 0)
             for name in sorted(set(by_arm[0]) | set(by_arm[1]))}
    old, new = control['prefill'], candidate['prefill']
    differences = {name: new[name] - old[name] for name in
                   ('kernel_ns', 'union_ns', 'span_ns', 'gap_ns', 'overlap_ns')}
    assert sum(delta.values()) == differences['kernel_ns']
    residual = (differences['kernel_ns'] - differences['overlap_ns']
                + differences['gap_ns'] - differences['span_ns'])
    assert residual == 0
    return dict(depth=control['depth'], kernel_delta_ns=delta,
                interval_deltas_ns=differences, closure_residual_ns=residual,
                complete_operator=True, performance_assessed=False)
