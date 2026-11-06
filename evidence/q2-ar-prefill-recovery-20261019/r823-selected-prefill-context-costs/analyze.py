# SPDX-License-Identifier: MIT
"""Attribute every selected-control prefill chunk from existing closed evidence."""
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def interval_oracle(rows):
    """Endpoint integration independent of the retained sorted-range union."""
    assert rows
    edges = Counter()
    total = 0
    for a, b, _ in rows:
        assert type(a) is int and type(b) is int and 0 <= a < b
        edges[a] += 1
        edges[b] -= 1
        total += b-a
    active, union, previous = 0, 0, None
    for time, delta in sorted(edges.items()):
        if previous is not None and active:
            union += time-previous
        active += delta
        assert active >= 0
        previous = time
    assert active == 0 and 0 < union <= total
    span = max(edges)-min(edges)
    return dict(kernel_ns=total, union_ns=union, span_ns=span,
                gap_ns=span-union, overlap_ns=total-union)


def partition(raw, expected_chunks):
    seen, events = set(), []
    for row in raw:
        identity = row['Agent_Id'], row['Dispatch_Id']
        assert identity not in seen
        seen.add(identity)
        a, b = int(row['Start_Timestamp']), int(row['End_Timestamp'])
        assert 0 <= a < b and row['Kernel_Name']
        events.append((a, b, row))
    startup, chunks, decode = [], [], []
    phase, decode_embeds = 'startup', 0
    for event in sorted(events, key=lambda q: (q[0], q[1])):
        row = event[2]
        if '::EmbedKernel(' in row['Kernel_Name']:
            group = [int(row[k]) for k in ('Workgroup_Size_X', 'Workgroup_Size_Y', 'Workgroup_Size_Z')]
            grid = [int(row[k]) for k in ('Grid_Size_X', 'Grid_Size_Y', 'Grid_Size_Z')]
            assert group == [256, 1, 1] and grid[1:] == [1, 1]
            if grid[0] == 2048*256:
                assert phase != 'decode'
                phase = 'prefill'
                chunks.append([])
            else:
                assert grid[0] == 256 and len(chunks) == expected_chunks
                assert phase == 'prefill'
                phase = 'decode'
                decode_embeds += 1
        (startup if phase == 'startup' else decode if phase == 'decode' else chunks[-1]).append(event)
    assert len(chunks) == expected_chunks and decode_embeds == 1 and decode
    assert sum(map(len, chunks))+len(startup)+len(decode) == len(events)
    return startup, chunks, decode


def write_csv(name, rows):
    assert rows
    with (H/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    base_path = E / 'r802-current-selected-prefill-reconciliation/analysis.json'
    assert sha(base_path) == '88d6b9a31b5e1f3a7824cd3b50b78f04d6029aa158a167b83f63b070cd18462f'
    base = read(base_path)
    assert base['passed'] and base['current_numeric_control'] == 'R757'
    assert base['unknown_names'] == base['unknown_duration_ns'] == 0
    assert base['original_frozen_review_exit'] == 1 and base['original_failure_preserved']
    assert base['corrected_CPU_review_passed'] and base['actual_control_case_review_exit'] == 0
    for name, expected in base['input_sha256'].items():
        assert sha(ROOT/name) == expected, name
    trace_path, = [ROOT/name for name in base['input_sha256'] if name.endswith('_kernel_trace.csv')]
    case_path, = [ROOT/name for name in base['input_sha256'] if name.endswith('-case-review.json')]
    helper_path = E/'r606-selected-sustained-profile/stage-helpers.py'
    aliases_path = E/'r759-current-prefill-costs/analysis.json'
    helpers = load(helper_path, 'qualified_R606_stage_helpers')
    aliases = read(aliases_path)['role_normalizations']
    saved = read(case_path)
    with trace_path.open() as f:
        raw = list(csv.DictReader(f))
    startup, chunks, decode = partition(raw, 128)
    prefill = [q for chunk in chunks for q in chunk]
    assert interval_oracle(prefill) == saved['prefill'] == base['totals_ns']
    assert interval_oracle(decode) == saved['decode']
    assert Counter(q[2]['Kernel_Name'] for q in prefill) == saved['prefill_counts']
    assert len(prefill) == base['complete_calls'] == 213756
    assert len({q[2]['Kernel_Name'] for q in prefill}) == base['complete_names'] == 57
    totals_by_kernel = Counter()
    intervals, family_rows, kernel_rows, points = [], [], [], []
    for i, chunk in enumerate(chunks):
        context = (i+1)*2048
        assert saved['chunks'][i]['frontier'] == context
        counts = Counter(q[2]['Kernel_Name'] for q in chunk)
        assert dict(counts) == saved['chunks'][i]['normalized_prefill_counts']
        geometry = Counter((q[2]['Kernel_Name'], *[int(q[2][key]) for key in
            ('Workgroup_Size_X', 'Workgroup_Size_Y', 'Workgroup_Size_Z', 'Grid_Size_X', 'Grid_Size_Y', 'Grid_Size_Z')]) for q in chunk)
        assert [[*key, count] for key, count in sorted(geometry.items())] == saved['chunks'][i]['normalized_all_kernel_geometry']
        values, family_ns, family_calls = Counter(), Counter(), Counter()
        for a, b, row in chunk:
            name = row['Kernel_Name']
            family = helpers.family(aliases.get(name, name))
            assert family != 'Other'
            values[name] += b-a
            family_ns[family] += b-a
            family_calls[family] += 1
        totals_by_kernel.update(values)
        t = interval_oracle(chunk)
        assert helpers.totals(chunk) == t
        assert sum(family_ns.values()) == sum(values.values()) == t['kernel_ns']
        intervals.append(dict(context=context, **t, start_ns=min(q[0] for q in chunk), end_ns=max(q[1] for q in chunk)))
        points.append(dict(context=context, family_ns=dict(family_ns), kernel_ns=dict(values), intervals=t))
        for family, ns in family_ns.items():
            family_rows.append(dict(context=context, family=family, kernel_ns=ns, calls=family_calls[family],
                                    share_percent=100*ns/t['kernel_ns']))
        for name, ns in values.items():
            kernel_rows.append(dict(context=context, kernel=name, kernel_ns=ns, calls=counts[name]))
    assert dict(totals_by_kernel) == saved['prefill_durations_ns']
    bridges = [dict(from_context=a['context'], to_context=b['context'], signed_ns=b['start_ns']-a['end_ns']) for a, b in zip(intervals, intervals[1:])]
    assert sum(q['span_ns'] for q in intervals)+sum(q['signed_ns'] for q in bridges) == base['totals_ns']['span_ns']
    assert sum(q['kernel_ns'] for q in intervals) == base['totals_ns']['kernel_ns']
    deltas = []
    for start, end in [(2048, 8192), (8192, 131072), (131072, 262144), (8192, 262144)]:
        old, new = points[start//2048-1], points[end//2048-1]
        families = {name: new['family_ns'].get(name, 0)-old['family_ns'].get(name, 0) for name in sorted(set(old['family_ns'])|set(new['family_ns']))}
        kernels = {name: new['kernel_ns'].get(name, 0)-old['kernel_ns'].get(name, 0) for name in sorted(set(old['kernel_ns'])|set(new['kernel_ns']))}
        dt = {key: new['intervals'][key]-old['intervals'][key] for key in old['intervals']}
        assert sum(families.values()) == sum(kernels.values()) == dt['kernel_ns']
        assert dt['kernel_ns']-dt['overlap_ns']+dt['gap_ns']-dt['span_ns'] == 0
        deltas.append(dict(from_context=start, to_context=end, family_delta_ns=families,
                           kernel_delta_ns=kernels, interval_delta_ns=dt, closure_residual_ns=0))
    # Independent endpoint controls include overlap, adjacent intervals and gaps.
    interval_fixtures = [([(0, 10, {}), (3, 7, {}), (10, 14, {})], dict(kernel_ns=18, union_ns=14, span_ns=14, gap_ns=0, overlap_ns=4)),
                         ([(0, 2, {}), (5, 8, {})], dict(kernel_ns=5, union_ns=5, span_ns=8, gap_ns=3, overlap_ns=0))]
    for fixture, expected in interval_fixtures:
        assert interval_oracle(fixture) == helpers.totals(fixture) == expected
    fixtures = []
    for i, grid in enumerate([2048*256, 2048*256, 256]):
        fixtures.append(dict(Agent_Id='1', Dispatch_Id=str(i), Kernel_Name='lie::EmbedKernel(', Start_Timestamp=str(10*i), End_Timestamp=str(10*i+1), Workgroup_Size_X='256', Workgroup_Size_Y='1', Workgroup_Size_Z='1', Grid_Size_X=str(grid), Grid_Size_Y='1', Grid_Size_Z='1'))
    partition(fixtures, 2)
    assert partition(list(reversed(fixtures)), 2) == partition(fixtures, 2)
    negative = []
    import copy
    mutations = [('duplicate', lambda q: q.append(dict(q[0]))), ('backward-time', lambda q: q[0].__setitem__('End_Timestamp', '-1')),
                 ('bad-embed-grid', lambda q: q[0].__setitem__('Grid_Size_X', '257')), ('bad-embed-group', lambda q: q[0].__setitem__('Workgroup_Size_X', '32')),
                 ('missing-chunk', lambda q: q.pop(1)), ('missing-decode', lambda q: q.pop()), ('decode-first', lambda q: q[0].__setitem__('Grid_Size_X', '256')),
                 ('prefill-after-decode', lambda q: q.append(dict(q[1], Dispatch_Id='4', Start_Timestamp='40', End_Timestamp='41')))]
    for name, mutation in mutations:
        q = copy.deepcopy(fixtures)
        mutation(q)
        try:
            partition(q, 2)
        except (AssertionError, KeyError, ValueError):
            negative.append(name)
        else:
            raise AssertionError('Accepted malformed trace fixture: '+name)
    for name, expected in base['input_sha256'].items():
        assert sha(ROOT/name) == expected
    result = dict(schema='lie.selected-prefill-context-costs.v1', passed=True,
                  source_sha256=sha(Path(__file__)), base_analysis_sha256=sha(base_path),
                  input_sha256=base['input_sha256'], selected_numeric_control='R757',
                  original_failed_window_verdict_preserved=True, original_control_review_passed=True,
                  chunks=128, prefill_calls=len(prefill), complete_names=57,
                  startup_calls=len(startup), decode_calls=len(decode),
                  totals=base['totals_ns'], points=points, signed_context_deltas=deltas,
                  endpoint_oracle_controls=len(interval_fixtures), malformed_trace_controls=negative,
                  physical_bandwidth_or_occupancy_measured=False, tensor_byte_pricing_changed=False,
                  diagnostic_profile_only=True, model_throughput_measured=False,
                  GPU_started=False, numerical_source_changed=False, normal_selected_changed=False,
                  quality_assessed=False, future_grant=False)
    (H/'analysis.json').write_text(json.dumps(result, indent=2)+'\n')
    write_csv('intervals.csv', intervals)
    write_csv('families.csv', family_rows)
    write_csv('kernels.csv', kernel_rows)
    write_csv('interchunk-bridges.csv', bridges)
    print(json.dumps({key: value for key, value in result.items() if key not in ['points', 'input_sha256', 'signed_context_deltas']}))


if __name__ == '__main__':
    main()
