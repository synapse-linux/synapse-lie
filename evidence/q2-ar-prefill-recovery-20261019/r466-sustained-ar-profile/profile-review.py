# SPDX-License-Identifier: MIT
"""Observed sustained AR steps, complete interval ledgers; no throughput claim."""
import collections
import csv
from pathlib import Path

import hashlib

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

def compare_prefill_profiles(control, candidate):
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
        values['HC complete down/SiLU/F32+half'] = profile['target_ns']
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

def geometry_counts(rows):
    counts = collections.Counter((r['Kernel_Name'], tuple(geometry(r)))
                                 for _, _, r in rows)
    return [[name, *shape, count] for (name, shape), count in sorted(counts.items())]


def trace_check(path, candidate, plan, depth):
    assert type(candidate) is bool and type(depth) is int and depth in [8192, 260096]
    native, private = plan['native_hc_kernel'], plan['candidate_hc_kernel']
    assert native != private
    events, seen = [], set()
    with Path(path).open() as stream:
        for row in csv.DictReader(stream):
            key = row['Agent_Id'], row['Dispatch_Id']
            assert key not in seen
            seen.add(key)
            start, end = int(row['Start_Timestamp']), int(row['End_Timestamp'])
            assert 0 <= start < end and row['Kernel_Name']
            assert all(x > 0 for x in geometry(row))
            events.append((start, end, row))
    chunks, steps, prelude = [], [], []
    phase = None
    for event in sorted(events, key=lambda e: (e[0], e[1])):
        row = event[2]
        if '::EmbedKernel(' in row['Kernel_Name']:
            grid = int(row['Grid_Size_X'])
            assert grid % 256 == 0
            if grid // 256 == 2048:
                assert not steps
                chunks.append([])
                phase = 'prefill'
            else:
                assert grid // 256 == 1 and len(chunks) == depth // 2048
                steps.append([])
                phase = 'decode'
        if phase == 'prefill':
            chunks[-1].append(event)
        elif phase == 'decode':
            steps[-1].append(event)
        else:
            prelude.append(event)
    assert len(chunks) == depth // 2048 and len(steps) == 128
    for before, after in zip(chunks + steps, (chunks + steps)[1:]):
        assert max(e[1] for e in before) <= min(e[0] for e in after), 'Phase boundary overlap'
    proofs, target, normalized = [], [], collections.Counter()
    selected, other = (private, native) if candidate else (native, private)
    for index, rows in enumerate(chunks):
        counts = collections.Counter(r['Kernel_Name'] for _, _, r in rows)
        assert counts[selected] == 96 and counts[other] == 0
        assert not any(('HcDownSiluHalfKernel' in n or 'HcDownFixedSurfaceKernel' in n)
                       and n not in (native, private) for n in counts)
        selected_geometry, normalized_rows = [], []
        for start, end, row in rows:
            copy = dict(row)
            if row['Kernel_Name'] == selected:
                assert geometry(row) == [256, 1, 1, 1280, 64, 1]
                target.append((start, end, row))
                selected_geometry.append(geometry(row))
                copy['Kernel_Name'] = native
            normalized_rows.append((start, end, copy))
        norm = collections.Counter(r['Kernel_Name'] for _, _, r in normalized_rows)
        normalized.update(norm)
        proofs.append(dict(frontier=2048*(index+1), normalized_prefill_counts=dict(norm),
            target_geometry=selected_geometry,
            normalized_all_kernel_geometry=geometry_counts(normalized_rows),
            target_ns=sum(end-start for start, end, r in rows if r['Kernel_Name'] == selected)))
    step_proofs = []
    for index, rows in enumerate(steps):
        counts = collections.Counter(r['Kernel_Name'] for _, _, r in rows)
        assert not any(n in counts for n in (native, private)), 'Prefill HC entered AR'
        router = sum(c for n, c in counts.items() if '::RouterTopKKernel<512u>' in n)
        epilogue = sum(c for n, c in counts.items() if '::MoeEpilogueKernel(' in n)
        embeds = sum(c for n, c in counts.items() if '::EmbedKernel(' in n)
        assert router == epilogue == 48 and embeds == 1
        step_proofs.append(dict(index=index, physical_input_position=depth+index,
            first_timestamp_ns=min(e[0] for e in rows),
            last_timestamp_ns=max(e[1] for e in rows),
            router_calls=router, moe_epilogue_calls=epilogue,
            counts=dict(counts), geometry=geometry_counts(rows),
            durations_ns=duration_map(rows), intervals=totals(rows)))
    prefill = [e for chunk in chunks for e in chunk]
    decode = [e for step in steps for e in step]
    assert sum(s['router_calls'] for s in step_proofs) // 48 == len(steps)
    assert sum(s['moe_epilogue_calls'] for s in step_proofs) // 48 == len(steps)
    step_gaps = [b['first_timestamp_ns']-a['last_timestamp_ns']
                 for a, b in zip(step_proofs, step_proofs[1:])]
    assert all(g >= 0 for g in step_gaps)
    return dict(path=str(path), sha256=sha(path), depth=depth, candidate=candidate,
        chunks=proofs, actual_prefill_chunks=len(chunks), actual_decode_steps=len(steps),
        token_divisor_derived_from_two_layer_counters=len(steps),
        normalized_prefill_counts=dict(normalized),
        prefill_counts=dict(collections.Counter(r['Kernel_Name'] for _, _, r in prefill)),
        decode_counts=dict(collections.Counter(r['Kernel_Name'] for _, _, r in decode)),
        prefill_durations_ns=duration_map(prefill), decode_durations_ns=duration_map(decode),
        target_durations_ns=duration_map(target), target_ns=sum(b-a for a, b, _ in target),
        target_calls=len(target), prefill=totals(prefill), decode=totals(decode),
        steps=step_proofs, between_step_gaps_ns=step_gaps,
        chronological_first=totals(steps[0]), remaining_127=totals(decode[len(steps[0]):]),
        prelude_dispatches=len(prelude), prelude_intervals=totals(prelude) if prelude else None,
        graph_API_or_replay_route_proven=False, performance_assessed=False)


def compare_profiles(control, candidate):
    prefill = compare_prefill_profiles(control, candidate)
    assert control['actual_decode_steps'] == candidate['actual_decode_steps'] == 128
    for old, new in zip(control['steps'], candidate['steps'], strict=True):
        assert old['index'] == new['index']
        assert old['physical_input_position'] == new['physical_input_position']
        assert old['counts'] == new['counts'] and old['geometry'] == new['geometry']
    old, new = control['decode'], candidate['decode']
    differences = {k: new[k]-old[k] for k in
                   ('kernel_ns', 'union_ns', 'span_ns', 'gap_ns', 'overlap_ns')}
    names = set(control['decode_durations_ns']) | set(candidate['decode_durations_ns'])
    delta = {n: candidate['decode_durations_ns'].get(n, 0)
                -control['decode_durations_ns'].get(n, 0) for n in sorted(names)}
    assert sum(delta.values()) == differences['kernel_ns']
    residual = differences['kernel_ns']-differences['overlap_ns']+differences['gap_ns']-differences['span_ns']
    assert residual == 0
    return dict(depth=control['depth'], prefill=prefill, decode=dict(
        interval_deltas_ns=differences, kernel_delta_ns=delta, closure_residual_ns=residual,
        all_128_steps_preserved=True), performance_assessed=False)
