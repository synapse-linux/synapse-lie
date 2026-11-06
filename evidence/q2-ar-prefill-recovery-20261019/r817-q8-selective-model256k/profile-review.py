# SPDX-License-Identifier: MIT
import collections,csv,hashlib
from pathlib import Path
def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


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
    values=collections.Counter()
    for start,end,row in rows:values[row['Kernel_Name']]+=end-start
    return dict(values)


def geometry(row):
    return[int(row[k])for k in ('Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z')]


# SPDX-License-Identifier: MIT
"""Source-bound eager/capture/replay evidence, separate from throughput."""
import collections
import csv
from pathlib import Path


def catalog_check(rows, candidate, binding):
    events = [r['kernel_plan'] for r in rows if r['event'] == 'kernel_dispatch']
    assert len(events) == 1
    actual = events[0]
    reference = binding['selected_parent_catalog']
    assert actual['supported'] and actual['host_dispatch_observed']
    assert actual['launch_verified'] is False
    assert actual['scope'] == 'admitted-selection-and-host-dispatch'
    assert len(actual['entries']) == len(reference['entries']) == 40
    eligible = {'indexer.k': (128, 2560, 0x1000),
                'indexer.q': (512, 2560, 0x1004),
                'shared.down': (2560, 640, 0x1004)}
    observed = []
    for old, new in zip(reference['entries'], actual['entries'], strict=True):
        target = new['phase'] == 'decode' and new['name'] in eligible
        for key in old:
            if key in ('dispatch_count', 'observed_route_mask'):
                continue
            expected = 13 if candidate and target and key == 'selected_variant' else old[key]
            assert new[key] == expected, (new['name'], new['phase'], key)
        mask = int(new['observed_route_mask'], 16)
        assert type(new['dispatch_count']) is int and new['dispatch_count'] >= 0
        if target:
            m, k, reached = eligible[new['name']]
            assert (new['m'], new['k'], new['storage_type']) == (m, k, 8)
            assert new['dispatch_count'] > 0
            assert mask == (reached if candidate else 4)
            observed.append(dict(name=new['name'], m=m, k=k, route_mask=mask,
                                 host_body_dispatches=new['dispatch_count']))
        else:
            assert mask & 0x1000 == 0, 'CU escaped its qualified decode roles'
    assert len(observed) == 3
    assert actual['fingerprint'] != reference['fingerprint'] if candidate else actual['fingerprint'] == reference['fingerprint']
    return dict(passed=True, host_admission_only=True, roles=observed,
                GPU_launch_proof_requires_trace_and_loaded_images=True)


def trace_check(path, candidate, plan, depth):
    assert type(candidate) is bool and type(depth) is int and depth == 8192
    native, new = plan['native_kernel'], plan['candidate_kernel']
    assert native != new
    events, seen = [], set()
    with Path(path).open() as source:
        for row in csv.DictReader(source):
            key = row['Agent_Id'], row['Dispatch_Id']
            assert key not in seen
            seen.add(key)
            start, end = int(row['Start_Timestamp']), int(row['End_Timestamp'])
            assert 0 <= start < end and row['Kernel_Name']
            events.append((start, end, row))
    chunks, steps, phase = [], [], None
    for start, end, row in sorted(events, key=lambda x: (x[0], x[1])):
        if '::EmbedKernel(' in row['Kernel_Name']:
            grid = int(row['Grid_Size_X'])
            assert grid % 256 == 0
            if grid // 256 == 2048:
                assert phase != 'decode'
                chunks.append([])
                phase = 'prefill'
            else:
                assert grid // 256 == 1 and len(chunks) == 4
                steps.append([])
                phase = 'decode'
        if phase == 'prefill':
            chunks[-1].append((start, end, row))
        elif phase == 'decode':
            steps[-1].append((start, end, row))
    assert len(chunks) == len(steps) == 4
    preparation = [v for v in events if v[2]['Kernel_Name'] == plan['pack_kernel']]
    assert len(preparation) == 96
    assert all(v[1] <= chunks[0][0][0] and geometry(v[2]) == [256, 1, 1, 409600, 1, 1]
               for v in preparation)
    proofs, normalized = [], collections.Counter()
    for index, rows in enumerate(chunks):
        counts = collections.Counter(row['Kernel_Name'] for _, _, row in rows)
        assert not counts[new]
        if index == 0:
            assert dict(counts) == plan['expected_control_2k_counts']
        normalized.update(counts)
        geos = collections.Counter((r['Kernel_Name'], tuple(geometry(r))) for _, _, r in rows)
        proofs.append(dict(frontier=2048 * (index + 1), normalized_prefill_counts=dict(counts),
            normalized_all_kernel_geometry=[[name, *shape, count]
                for (name, shape), count in sorted(geos.items())]))
    decode = [v for step in steps for v in step]
    prefill = [v for chunk in chunks for v in chunk]
    targets, step_proofs, normalized_decode = [], [], collections.Counter()
    decode_geos = collections.Counter()
    # Source-bound Forward key is constant for these four ordinary AR forwards:
    # one eager body, one capture+launch, then two replays. Host catalogs alone
    # cannot count graph execution; this gate checks the actual four GPU steps.
    generic_shapes = {128: 12, 512: 12, 2560: 97, 10240: 1}
    for index, step in enumerate(steps):
        native_shapes, cu_shapes = collections.Counter(), collections.Counter()
        for start, end, row in step:
            name, shape = row['Kernel_Name'], geometry(row)
            if name in (native, new):
                assert shape[0:3] == [32, 1, 1] and shape[4:] == [1, 1]
                assert shape[3] % 32 == 0
                m = shape[3] // 32
                assert m in generic_shapes
                (cu_shapes if name == new else native_shapes)[m] += 1
                targets.append((start, end, row))
            if name == new:
                name = native
            normalized_decode[name] += 1
            decode_geos[(name, tuple(shape))] += 1
        expected_cu = ({128: 12} if index == 0 else {128: 12, 512: 12, 2560: 48}) if candidate else {}
        expected_native = {m: count - expected_cu.get(m, 0) for m, count in generic_shapes.items()
                           if count > expected_cu.get(m, 0)}
        assert dict(cu_shapes) == expected_cu, (index, cu_shapes, expected_cu)
        assert dict(native_shapes) == expected_native, (index, native_shapes, expected_native)
        step_proofs.append(dict(step=index, execution='eager' if index == 0 else 'captured-or-replayed',
                                native_shapes=dict(native_shapes), CU_shapes=dict(cu_shapes)))
    counts = collections.Counter(row['Kernel_Name'] for _, _, row in decode)
    assert counts[new] == (228 if candidate else 0)
    assert len(targets) == 488
    return dict(path=str(path), sha256=sha(path), depth=depth, candidate=candidate,
        chunks=proofs, actual_prefill_chunks=4, actual_decode_forwards=4,
        execution_steps=step_proofs, normalized_prefill_counts=dict(normalized),
        prefill_counts=dict(collections.Counter(r['Kernel_Name'] for _, _, r in prefill)),
        decode_counts=dict(counts), normalized_decode_counts=dict(normalized_decode),
        normalized_all_decode_geometry=[[name, *shape, count]
            for (name, shape), count in sorted(decode_geos.items())],
        prefill_durations_ns=duration_map(prefill), decode_durations_ns=duration_map(decode),
        target_durations_ns=duration_map(targets), target_ns=sum(b - a for a, b, _ in targets),
        target_calls=488, actual_CU_mode_calls=counts[new], prefill=totals(prefill),
        decode=totals(decode), actual_CU_mode_launch_verified=candidate,
        unqualified_large_K_native_verified=True, HC_preparation_calls=len(preparation),
        performance_assessed=False)


def compare_profiles(control, candidate):
    assert not control['candidate'] and candidate['candidate']
    assert control['depth'] == candidate['depth'] == 8192
    assert control['normalized_prefill_counts'] == candidate['normalized_prefill_counts']
    assert control['normalized_decode_counts'] == candidate['normalized_decode_counts']
    assert control['normalized_all_decode_geometry'] == candidate['normalized_all_decode_geometry']
    for old, new in zip(control['chunks'], candidate['chunks'], strict=True):
        assert old == new
    ledgers = {}
    for phase in ('prefill', 'decode'):
        by_arm = []
        for profile in (control, candidate):
            values = dict(profile[phase + '_durations_ns'])
            assert profile['target_ns'] == sum(profile['target_durations_ns'].values())
            if phase == 'decode':
                for name, value in profile['target_durations_ns'].items():
                    assert values[name] >= value
                    values[name] -= value
                values = {name: value for name, value in values.items() if value}
                values['Original generic Q8 WGP/selective-CU operator'] = profile['target_ns']
            by_arm.append(values)
        delta = {name: by_arm[1].get(name, 0) - by_arm[0].get(name, 0)
                 for name in sorted(set(by_arm[0]) | set(by_arm[1]))}
        old, new = control[phase], candidate[phase]
        differences = {name: new[name] - old[name]
                       for name in ('kernel_ns', 'union_ns', 'span_ns', 'gap_ns', 'overlap_ns')}
        assert sum(delta.values()) == differences['kernel_ns']
        residual = differences['kernel_ns'] - differences['overlap_ns'] + differences['gap_ns'] - differences['span_ns']
        assert residual == 0
        ledgers[phase] = dict(kernel_delta_ns=delta, interval_deltas_ns=differences,
                             closure_residual_ns=residual)
    return dict(depth=8192, phase_ledgers=ledgers, target_phase='ordinary AR',
                complete_operator=True, performance_assessed=False)
