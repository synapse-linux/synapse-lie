# SPDX-License-Identifier: MIT
"""Independent saved-array, encoded FP64, graph, image and timing checks."""
import gzip
import hashlib
import importlib.util
import json
import math
import struct
from pathlib import Path

G, M, K, W = 16, 2560, 6144, 16711680
ROWS = [1024, 1025, 1055, 2047, 2048, 2049]
NUMERIC_ROWS = [n for _ in (0, 2, 14) for n in ROWS for _ in range(2)] + [2048] * 3
CANARY = struct.pack('<I', 0x7fc12345)


def sibling(name):
    path = Path(__file__).with_name(name + '.py')
    spec = importlib.util.spec_from_file_location(name.replace('-', '_'), path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exact(stream, size):
    value = stream.read(size)
    assert len(value) == size, 'Short saved array or witness'
    return value


def check_chunk(a, b, offset, n, count):
    import numpy as np
    assert count == n * M + 2 * G and 0 <= offset < count * 4
    assert len(a) == len(b) == min(16384, count * 4 - offset) and a == b, 'Full arrays differ'
    for low, high in ((0, G * 4), ((G + n * M) * 4, count * 4)):
        begin, end = max(low, offset), min(high, offset + len(a))
        if end > begin:
            assert a[begin - offset:end - offset] == CANARY * ((end - begin) // 4), 'Guard write'
    begin, end = max(G * 4, offset), min((G + n * M) * 4, offset + len(a))
    if end > begin:
        values = np.frombuffer(a[begin - offset:end - offset], dtype='<f4')
        assert np.isfinite(values).all(), 'Required store missing or nonfinite'


def arrays_check(stream):
    hashes, witnesses = [], {}
    for trial, n in enumerate(NUMERIC_ROWS + [2048] * (3 + 14 * 3)):
        count = n * M + 2 * G
        assert struct.unpack('<4Q', exact(stream, 32)) == (trial, n, M, count), 'Array shape/order'
        digest = hashlib.sha256()
        slots = {4 * (G + t * M + r): (ti, ri)
                 for ti, t in enumerate((0, 1, n // 2, n - 1))
                 for ri, r in enumerate((0, 1, M // 2, M - 1))}
        sample = [[None] * 4 for _ in range(4)]
        for offset in range(0, count * 4, 16384):
            size = min(16384, count * 4 - offset)
            a, b = exact(stream, size), exact(stream, size)
            check_chunk(a, b, offset, n, count)
            digest.update(a)
            for index, (t, r) in slots.items():
                if offset <= index < offset + size:
                    sample[t][r] = a[index - offset:index - offset + 4]
        hashes.append(digest.hexdigest())
        if trial < 42:
            assert all(value is not None for row in sample for value in row)
            witnesses[trial] = b''.join(value for row in sample for value in row)
        else:
            bank = (trial - 42) % 3
            assert hashes[-1] == hashes[39 + bank], 'Timed complete output changed from reference'
    assert len(hashes) == 84 and stream.read(1) == b'', 'Extra saved array record'
    return hashes, witnesses


def witness_check(weights, inputs, output):
    import numpy as np
    assert len(weights) == 4 * (K // 32) * 34 and len(inputs) == 4 * K * 2 and len(output) == 128
    dtype = np.dtype([('scale', '<f2'), ('code', 'i1', (32,))])
    source = np.frombuffer(weights, dtype=dtype).reshape(4, K // 32)
    scales = source['scale'].astype('<f4')
    codes = source['code'].astype('<f4')
    w = (scales[:, :, None] * codes).astype('<f2').astype('<f8').reshape(4, K)
    x = np.frombuffer(inputs, dtype='<f2').astype('<f8').reshape(4, K)
    actual = np.frombuffer(output, dtype='<f4').astype('<f8').reshape(2, 4, 4)
    assert np.isfinite(w).all() and np.isfinite(x).all() and np.isfinite(actual).all()
    maximum = 0.
    for ti in range(4):
        for ri in range(4):
            products = w[ri] * x[ti]
            reference = math.fsum(products.tolist())
            absolute = math.fsum(abs(v) for v in products.tolist())
            for arm in range(2):
                error = abs(float(actual[arm, ti, ri]) - reference)
                assert error <= absolute * 1e-5 + 1e-9, 'Independent encoded FP64 oracle failed'
                maximum = max(maximum, error)
    assert output[:64] == output[64:], 'FP64 witness arms differ'
    return maximum


def oracle_check(stream, bound_outputs):
    records, maximum, sources = 0, 0., []
    for trial, n in enumerate(NUMERIC_ROWS + [2048] * 3):
        assert struct.unpack('<4Q', exact(stream, 32)) == (trial, n, M, K), 'Witness shape/order'
        weights, inputs, outputs = exact(stream, 4 * (K // 32) * 34), exact(stream, 4 * K * 2), exact(stream, 128)
        assert outputs[:64] == outputs[64:] == bound_outputs[trial], 'Witness not bound to full saved outputs'
        maximum = max(maximum, witness_check(weights, inputs, outputs))
        sources.append((hashlib.sha256(weights).hexdigest(), hashlib.sha256(inputs).hexdigest(), outputs[:64]))
        records += 1
    assert records == 42 and stream.read(1) == b''
    graph = sources[36:39]
    assert len({w for w, _, _ in graph}) == 1 and len({x for _, x, _ in graph}) == 3
    assert len({v for _, _, v in graph}) == 3, 'Changed graph inputs did not change outputs'
    assert len({w for w, _, _ in sources[39:42]}) == len({x for _, x, _ in sources[39:42]}) == 3
    return dict(records=records, FP64_samples=records * 32, max_abs=maximum,
                graph_sources_changed=True, all_witnesses_bound_to_full_outputs=True)


def graph_check(record, symbols, arm):
    count = 2 if arm == -1 else 3
    assert record.keys() == {'output_graph', 'timing_arm', 'bindings', 'nodes', 'edges'}
    assert record['output_graph'] is True and type(record['timing_arm']) is int and record['timing_arm'] == arm
    bindings, nodes = record['bindings'], record['nodes']
    assert len(bindings) == len(nodes) == count and len(record['edges']) == count - 1
    assert sorted(record['edges']) == [[i, i + 1] for i in range(count - 1)]
    assert sorted(node['id'] for node in nodes) == list(range(count))
    spans = []
    for index, b in enumerate(bindings):
        assert len(b) == 4 and all(type(v) is int for v in b) and b[3] == 2048
        for slot, (pointer, size) in enumerate(zip(b[:3], (W, 2048 * K * 2, 2048 * M * 4), strict=True)):
            assert pointer > 0 and pointer + size < 2**64 and pointer % (2 if slot == 0 else 16) == 0
            same = (pointer, pointer + size, slot)
            if same in spans:
                assert arm == -1 and slot < 2, 'Unexpected alias between timing banks'
                continue
            assert all(pointer >= end or start >= pointer + size for start, end, _ in spans), 'Graph buffer overlap'
            spans.append(same)
        node = next(v for v in nodes if v['id'] == index)
        assert node.keys() == {'id', 'name', 'grid', 'block', 'dynamic_lds', 'argument_hex'}
        wanted = 'parent' if (index if arm == -1 else arm) == 0 else 'candidate'
        assert node['name'] == symbols[wanted] and node['grid'] == [16, 10, 1] and node['block'] == [256, 1, 1]
        assert type(node['dynamic_lds']) is int and node['dynamic_lds'] == 0
        words = b[:3] + [2048, M, K, 0, 0, 0, 0, 0]
        assert node['argument_hex'] == [struct.pack('<Q', v).hex() for v in words] + [bytes(72).hex()]
    return dict(nodes=count, argument_values=count * 12, edges=count - 1)


def timing_check(rows):
    assert len(rows) == 14
    for index, row in enumerate(rows):
        assert row.keys() == {'timing_round', 'warmup', 'first', 'calls', 'conditioning_calls', 'native_ms', 'candidate_ms'}
        assert type(row['timing_round']) is int and row['timing_round'] == index
        assert row['warmup'] is (index < 2) and row['first'] == index % 2
        assert row['calls'] == 48 and row['conditioning_calls'] == 24
        assert all(type(row[k]) in (float, int) and math.isfinite(row[k]) and row[k] > 0 for k in ('native_ms', 'candidate_ms'))
    means = {key: math.fsum(row[key] for row in rows[2:]) / (12 * 48) for key in ('native_ms', 'candidate_ms')}
    strata = {}
    for first in (0, 1):
        sample = [r for r in rows[2:] if r['first'] == first]
        assert len(sample) == 6
        a, b = (math.fsum(r[key] for r in sample) / (6 * 48) for key in ('native_ms', 'candidate_ms'))
        strata[str(first)] = dict(native_ms_per_call=a, candidate_ms_per_call=b, latency_delta_percent=(b / a - 1) * 100)
    return dict(pairs=rows, native_ms_per_call=means['native_ms'], candidate_ms_per_call=means['candidate_ms'],
                latency_delta_percent=(means['candidate_ms'] / means['native_ms'] - 1) * 100,
                faster_pairs=sum(r['candidate_ms'] < r['native_ms'] for r in rows[2:]),
                measured_pairs=12, order_strata=strata, model_throughput_claim=False)


def raw_payload():
    import numpy as np
    blocks = np.arange(W // 34, dtype=np.uint32)
    data = np.empty((W // 34, 34), dtype=np.uint8)
    data[:, 0] = blocks & 255; data[:, 1] = (blocks >> 8) & 255
    for q in range(32):
        data[:, q + 2] = ((blocks * 37 + q * 19) ^ (blocks >> 8)) & 255
    assert len(np.unique(data[:65536, :2].copy().view('<u2'))) == 65536
    return data.tobytes()


def check(root, want):
    root = Path(root)
    raw = (root / 'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == want
    plan = json.loads(raw)
    assert plan['schema'] == 'synapse-lie.output-q8-address-component.v1' and plan['kind'] in ('raw', 'numerical')
    assert plan['performance_assessed'] is False
    for name, digest in plan['staged_sha256'].items():
        with (root / name).open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == digest
    loaded = sibling('review-ssm-register-b').loaded_check(root, plan)
    logs = [json.loads(line) for line in (root / 'fixture.jsonl').read_text().splitlines()]
    assert json.loads((root / 'fixture-exit.json').read_text())['actual_exit_code'] == 0
    if plan['kind'] == 'raw':
        assert len(logs) == 17
        for index, line in enumerate(logs[:-1]):
            assert line == dict(q8_transport=True, phase=(index // 2) * 2, arm=index % 2, bytes=W, mismatches=0, guards=True)
        assert logs[-1] == dict(complete=True, cases=16, closed=True, archive_closed=True, performance_assessed=False)
        with gzip.open(root / 'arrays.bin.gz', 'rb') as stream:
            hashes = sibling('review-ssm-q8-byte-transport').check_archive(stream, raw_payload())
        return dict(passed=True, raw_records=16, all_65536_scale_bit_patterns=True, alignment_phases=8,
                    full_observed_array_sha256=hashes, loaded_codeobjects=loaded, performance_assessed=False)
    assert len(logs) == 60
    numerical = [r for r in logs if 'case' in r]
    assert len(numerical) == 39
    for index, row in enumerate(numerical):
        assert row['case'] == index and row['rows'] == NUMERIC_ROWS[index]
        assert row['phase'] == ((0, 2, 14)[index // 12] if index < 36 else 0)
        assert row['graph'] is (index >= 36) and row['mismatched_values'] == 0
        assert all(row[k] is True for k in ('finite', 'guards', 'inputs_unchanged', 'detector_verified'))
        assert row['fp64_samples_per_arm'] == 16 and math.isfinite(row['fp64_max_abs']) and row['fp64_max_abs'] >= 0
    references = [r for r in logs if 'reference' in r]
    assert references == [dict(reference=39 + bank, bank=bank, fp64_samples_per_arm=16) for bank in range(3)]
    graphs = [r for r in logs if 'output_graph' in r]
    assert len(graphs) == 3
    graph_proofs = [graph_check(row, plan['function_symbols'], arm) for row, arm in zip(graphs, (-1, 0, 1), strict=True)]
    timings = timing_check([r for r in logs if 'timing_round' in r])
    assert logs[-1] == dict(complete=True, numerical_cases=39, records=84, graph_replays=3, timing_rounds=14,
                           closed=True, archive_closed=True, oracle_closed=True, model_inference=False)
    with gzip.open(root / 'arrays.bin.gz', 'rb') as stream:
        hashes, bound = arrays_check(stream)
    with gzip.open(root / 'arrays.bin.gz.oracle.gz', 'rb') as stream:
        oracle = oracle_check(stream, bound)
    return dict(passed=True, model_inference=False, quality_assessed=False, full_array_pairs=84,
                numerical_cases=39, raw_source_alignment_phases=[0, 2, 14], graph_replays=3,
                all_array_sha256=hashes, FP64=oracle, actual_graphs=graph_proofs,
                loaded_codeobjects=loaded, timing=timings, performance_assessed=True, normal_model_selected=False)


if __name__ == '__main__':
    import sys
    import traceback
    root, want = Path(sys.argv[1]), sys.argv[2]
    out = dict(passed=False, plan_sha256=want)
    try:
        out.update(check(root, want))
    except BaseException as error:
        out.update(error=repr(error), traceback=traceback.format_exc())
    (root / 'independent-review.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out))
    raise SystemExit(0 if out['passed'] else 1)
