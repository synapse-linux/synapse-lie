# SPDX-License-Identifier: MIT
"""Independent saved-array/graph reader for the fixed C1 HC-up GPU fixture.

This module never launches a kernel. Synthetic tests of its rejection paths do
not qualify numerical objects. Only the complete saved GPU archive can do so.
"""
import gzip
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

HIDDEN, RANK, STREAMS, BANKS, GUARD = 2560, 320, 4, 16, 128
INPUT_COUNTS = (HIDDEN * RANK * STREAMS + 2 * GUARD,
                RANK + 2 * GUARD, STREAMS * HIDDEN + 2 * GUARD,
                STREAMS * STREAMS * HIDDEN + 2 * GUARD)
PAYLOADS = (HIDDEN, 40, STREAMS * HIDDEN)
COUNTS = tuple(n + 2 * GUARD for n in PAYLOADS)
REQUIRED_BYTES = (6553600, 1280, 40960, 163840, 10240, 160, 40960)
CANARY = np.float32(-83.125).view(np.uint32).item()
GAMMA32 = 32 * 2**-24 / (1 - 32 * 2**-24)


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def exact_outputs(native, candidate, origin, injected, witness):
    need(origin in (4, 16, GUARD), 'Unsupported payload origin')
    need(len(native) == len(candidate) == 3, 'Missing destination')
    for slot, (a, b) in enumerate(zip(native, candidate, strict=True)):
        need(a.dtype == b.dtype == np.dtype('<f4'), 'Output type differs')
        need(a.shape == b.shape == (COUNTS[slot],), 'Output length differs')
        need(np.array_equal(a.view('<u4'), b.view('<u4')), 'Output bits differ')
        active = slot == 0 or (injected if slot == 1 else witness)
        bits = a.view('<u4')
        if active:
            end = origin + PAYLOADS[slot]
            need(np.isfinite(a[origin:end]).all(), 'Nonfinite active output')
            need((bits[:origin] == CANARY).all() and
                 (bits[end:] == CANARY).all(), 'Output guard changed')
        else:
            need((bits == CANARY).all(), 'Disabled destination written')


def fp64_outputs(inputs, origin):
    """Independent dense FP64 formula; no GPU reduction-tree emulation."""
    need(len(inputs) == 4, 'Missing encoded input')
    for index, (array, count) in enumerate(zip(inputs, INPUT_COUNTS, strict=True)):
        need(array.shape == (count,), 'Encoded input length differs')
        need(array.dtype == np.dtype('<u2' if index == 0 else '<f4'), 'Input type differs')
        values = array.view('<f2') if index == 0 else array
        need(np.isfinite(values).all(), 'Nonfinite encoded input')
    w, low, norm, iw = inputs
    matrix = w[origin:origin + HIDDEN * RANK * STREAMS].view('<f2').astype(np.float64)
    matrix = matrix.reshape(STREAMS, HIDDEN, RANK)
    low = low[origin:origin + RANK].astype(np.float64)
    terms = matrix * low[None, None, :]
    gates = terms.sum(axis=2)
    gate_bound = np.abs(terms).sum(axis=2) * GAMMA32 + 1e-10
    # Stable sigmoid prevents overflow from finite large-magnitude fixtures.
    decay = np.exp(-np.abs(gates))
    sigmoid = np.where(gates >= 0, 1 / (1 + decay), decay / (1 + decay))
    normalized = norm[origin:origin + HIDDEN * STREAMS].astype(np.float64).reshape(STREAMS, HIDDEN)
    mixed = (normalized * sigmoid).sum(axis=0) / STREAMS
    # Dot-product roundoff propagates through sigmoid's derivative <= 1/4.
    # The additional fixed term bounds original float sigmoid/mix arithmetic;
    # exact-to-parent bits remain a separate, strictly enforced requirement.
    mixed_bound = (np.abs(normalized) * (np.minimum(gate_bound / 4, 1) + 2e-6)).sum(axis=0) / STREAMS + 1e-8
    injection_weights = iw[origin:origin + HIDDEN * STREAMS * STREAMS].astype(np.float64)
    injection_terms = injection_weights.reshape(STREAMS, STREAMS, 10, 256) * normalized.reshape(1, STREAMS, 10, 256)
    injection = injection_terms.sum(axis=(1, 3))
    injection_bound = np.abs(injection_terms).sum(axis=(1, 3)) * GAMMA32 + 1e-10
    return (mixed, injection.reshape(-1), gates.reshape(-1)), (mixed_bound, injection_bound.reshape(-1), gate_bound.reshape(-1))


def numerical_record(inputs, native, candidate, origin, injected, witness):
    exact_outputs(native, candidate, origin, injected, witness)
    expected, bounds = fp64_outputs(inputs, origin)
    maxima, checked = [], []
    for slot in range(3):
        active = slot == 0 or (injected if slot == 1 else witness)
        if not active:
            maxima.append(0.0)
            checked.append(0)
            continue
        actual = native[slot][origin:origin + PAYLOADS[slot]].astype(np.float64)
        error = np.abs(actual - expected[slot])
        need(np.isfinite(error).all() and (error <= bounds[slot]).all(), 'Full-row FP64 oracle differs')
        maxima.append(float(error.max()))
        checked.append(len(error))
    return dict(max_abs_by_destination=maxima, FP64_rows_by_destination=checked)


def operand_pattern(inputs, pattern):
    w, *vectors = inputs
    index = np.arange(len(w), dtype=np.uint32)
    if pattern == 1:
        need(np.array_equal(w, (0x7bff | ((index % 2) * 0x8000)).astype('<u2')), 'Extreme weight pattern differs')
    elif pattern == 2:
        need((w[index % 5 != 0] == 0).all(), 'Sparse weight pattern differs')
    elif pattern == 3:
        need(((w & 0x7fff) > 0).all() and ((w & 0x7fff) < 1024).all(), 'Half-subnormal pattern differs')
    elif pattern == 4:
        need(((w & 0x7fff) == 0).all() and len(np.unique(w)) == 2, 'Signed-zero weight pattern differs')
    elif pattern == 7:
        need(np.array_equal(w, (0x3c00 | (((index // RANK) % 2) * 0x8000)).astype('<u2')), 'Alternating row pattern differs')
    else:
        exponent = (w >> 10) & 31
        need(((exponent >= 9) & (exponent <= 19)).all() and len(np.unique(w)) > 16, 'Asymmetric weight pattern differs')
    for vector in vectors:
        index = np.arange(len(vector), dtype=np.uint32)
        if pattern == 1:
            need(np.array_equal(vector, np.where(index % 2, -1024, 1024).astype('<f4')), 'Extreme float pattern differs')
        elif pattern == 2:
            expected = np.where(index % 17, 0, np.where(index % 2, -1, 1)).astype('<f4')
            need(np.array_equal(vector, expected), 'Sparse float pattern differs')
        elif pattern == 4:
            need((vector == 0).all() and len(np.unique(vector.view('<u4'))) == 2, 'Signed-zero float pattern differs')
        elif pattern == 6:
            expected = np.where(index % 11, ((index % 13).astype(np.int32) - 6) * 0.125, 1e-6).astype('<f4')
            need(np.array_equal(vector.view('<u4'), expected.view('<u4')), 'Cancellation float pattern differs')
        else:
            need(len(np.unique(vector)) > 16 and np.isfinite(vector).all(), 'Asymmetric float pattern differs')


def expected_headers():
    headers = []
    for origin in (4, 16, GUARD):
        headers.extend((0, 0, pattern, origin, 1, 1) for pattern in range(5))
    headers.extend((0, 0, 6, GUARD, injected, witness)
                   for injected in (0, 1) for witness in (0, 1))
    headers.append((0, 0, 7, GUARD, 1, 1))
    headers.extend((0, 0, 8 + replay, GUARD, 1, 1) for replay in range(3))
    headers.extend((1, bank, 0, GUARD, 1, 0) for bank in range(BANKS))
    for _round in range(14):
        headers.extend((2, 23 + bank, 0, GUARD, 1, 0) for bank in range(BANKS))
    need(len(headers) == 263, 'Internal record scope differs')
    return headers


def read_exact(stream, count):
    data = stream.read(count)
    need(len(data) == count, 'Truncated numerical archive')
    return data


def scan_archive(path):
    references, bank_hashes, summaries = {}, [], []
    base, previous = None, None
    previous_graph_output = None
    total_elements, timed_arrays = 0, 0
    with gzip.open(path, 'rb') as stream:
        need(read_exact(stream, 8) == b'LIEHCUSW', 'Wrong archive magic')
        for record_id, spec in enumerate(expected_headers()):
            header = struct.unpack('<16Q', read_exact(stream, 128))
            kind, ref, pattern, origin, injected, witness = spec
            lengths = (0, 0, 0, 0) if kind == 2 else INPUT_COUNTS
            need(header == (record_id, *spec, *lengths, *COUNTS, 0, 0), 'Record header/order differs')
            inputs = None
            if kind != 2:
                inputs = tuple(np.frombuffer(read_exact(stream, n * (2 if i == 0 else 4)),
                    dtype='<u2' if i == 0 else '<f4') for i, n in enumerate(lengths))
            a, b = [], []
            for count in COUNTS:
                a.append(np.frombuffer(read_exact(stream, count * 4), dtype='<f4'))
                b.append(np.frombuffer(read_exact(stream, count * 4), dtype='<f4'))
            exact_outputs(a, b, origin, bool(injected), bool(witness))
            total_elements += sum(COUNTS)
            if kind == 2:
                need(ref in references, 'Unknown timed input reference')
                need(all(np.array_equal(x.view('<u4'), y.view('<u4')) for x, y in zip(a, references[ref], strict=True)), 'Timed destination differs from eager reference')
                timed_arrays += 6
                continue
            if not 20 <= record_id < 23:
                operand_pattern(inputs, pattern)
            summaries.append(numerical_record(inputs, a, b, origin, bool(injected), bool(witness)))
            if record_id == 10:  # Eager pattern0 at the aligned payload origin.
                base = (digest(inputs[0]), tuple(array.copy() for array in inputs[1:]))
                previous_graph_output = tuple(digest(array) for array in a)
            if 20 <= record_id < 23:
                need(base is not None and digest(inputs[0]) == base[0], 'Changed graph weights differ')
                source = base[1] if previous is None else previous
                replay = record_id - 20
                expected = tuple((array * np.float32(0.5) + np.float32((replay + 1) * 0.125)).astype('<f4') for array in source)
                need(all(np.array_equal(x.view('<u4'), y.view('<u4')) for x, y in zip(inputs[1:], expected, strict=True)), 'Changed graph operands did not advance')
                output_digest = tuple(digest(array) for array in a)
                need(output_digest != previous_graph_output, 'Graph outputs ignored changed inputs')
                previous_graph_output = output_digest
                previous = tuple(array.copy() for array in inputs[1:])
            if kind == 1:
                references[record_id] = a
                bank_hashes.append(digest(inputs[0]))
        need(stream.read(1) == b'', 'Trailing numerical archive record')
    need(len(references) == len(set(bank_hashes)) == BANKS, 'Timing weight banks are not distinct')
    need(len(summaries) == 39 and timed_arrays == 1344, 'Incomplete numerical record scope')
    return dict(passed=True, records=263, encoded_operand_cases=39,
        full_output_pairs=263, complete_output_elements_compared=total_elements,
        changed_input_graph_replays=3, timed_complete_arrays=timed_arrays,
        distinct_timing_weight_banks=BANKS,
        FP64_rows_by_destination=[sum(item['FP64_rows_by_destination'][slot] for item in summaries) for slot in range(3)],
        max_abs_by_destination=[max(item['max_abs_by_destination'][slot] for item in summaries) for slot in range(3)],
        exact_to_parent_bits=True, inputs_are_synthetic=True, model_inference=False)


def graph_contract(events, names):
    need(len(names) == 2 and all(len(row) == 2 for row in names), 'Missing exact function names')
    for event in events:
        keys = [key for key in ('graph_bank', 'graph_node', 'graph_edge') if key in event]
        need(len(keys) <= 1, 'Ambiguous graph record')
        if keys:
            need(event[keys[0]] in ('changed', 'timing-0', 'timing-1'), 'Unexpected graph label')
    inventory = {}
    for label, count, arm, witness in [('changed', 2, None, True), ('timing-0', BANKS, 0, False), ('timing-1', BANKS, 1, False)]:
        banks = [r for r in events if r.get('graph_bank') == label]
        nodes = [r for r in events if r.get('graph_node') == label]
        edges = [r for r in events if r.get('graph_edge') == label]
        need(len(banks) == len(nodes) == count and len(edges) == count - 1, 'Graph inventory differs')
        need(sorted(r['bank'] for r in banks) == sorted(r['bank'] for r in nodes) == list(range(count)), 'Duplicate/missing graph bank')
        banks.sort(key=lambda r: r['bank'])
        nodes.sort(key=lambda r: r['bank'])
        for bank, node in zip(banks, nodes, strict=True):
            actual_arm = bank['bank'] if arm is None else arm
            need(bank['injected'] is True and bank['witness'] is witness, 'Graph optional roles differ')
            pointers, sizes = bank['pointers'], bank['bytes']
            need(len(pointers) == len(sizes) == 7, 'Graph role count differs')
            expected_sizes = REQUIRED_BYTES if witness else (*REQUIRED_BYTES[:6], 0)
            need(tuple(sizes) == expected_sizes, 'Graph role bytes differ')
            for role, (ptr, size) in enumerate(zip(pointers, sizes, strict=True)):
                alignment = 8 if role == 0 else 16 if role == 1 else 4
                need(type(ptr) is int and 0 <= ptr < 2**64 and ptr % alignment == 0, 'Graph pointer/alignment differs')
                need((ptr > 0 and ptr + size < 2**64) if size else ptr == 0, 'Graph missing/disabled role differs')
                for prior in range(role):
                    if size and sizes[prior]:
                        need(ptr + size <= pointers[prior] or pointers[prior] + sizes[prior] <= ptr, 'Graph roles overlap')
            need(node['arm'] == actual_arm and node['symbol'] == names[actual_arm][int(witness)], 'Captured function differs')
            need(node['arguments'] == pointers and node['grid'] == [160 if actual_arm else 320, 1, 1] and node['block'] == [256, 1, 1] and node['dynamic_lds'] == 0, 'Captured launch differs')
        need(sorted((r['from'], r['to']) for r in edges) == [(i, i + 1) for i in range(count - 1)], 'Captured dependencies differ')
        inventory[label] = banks
    need(len([r for r in events if any(k in r for k in ('graph_bank', 'graph_node', 'graph_edge'))]) == 99, 'Unexpected graph contract record')
    for bank in range(BANKS):
        a, b = inventory['timing-0'][bank], inventory['timing-1'][bank]
        need(a['pointers'][:4] == b['pointers'][:4], 'Timing arms use different operands')
        need(all(x != y for x, y in zip(a['pointers'][4:6], b['pointers'][4:6], strict=True)), 'Timing arms share destinations')
    need(inventory['changed'][0]['pointers'][:4] == inventory['changed'][1]['pointers'][:4], 'Changed graph arms use different operands')
    ranges = []
    for banks in inventory.values():
        for bank in banks:
            for role, (pointer, size) in enumerate(zip(bank['pointers'], bank['bytes'], strict=True)):
                if not size:
                    continue
                for old, count, prior in ranges:
                    identical_input = role < 4 and role == prior and pointer == old and size == count
                    need(identical_input or pointer + size <= old or old + count <= pointer, 'Graph bank/destination allocations overlap')
                ranges.append((pointer, size, role))
    return dict(graphs=3, nodes=34, edges=31, explicit_arguments=238)


def timing_contract(events):
    rows = [r for r in events if 'timing_round' in r]
    need(len(rows) == 14, 'Incomplete timing rounds')
    for index, row in enumerate(rows):
        need(row['timing_round'] == index and row['warmup'] is (index < 2) and row['first'] == index % 2, 'Timing order/warmup differs')
        need(row['calls'] == 192 and row['conditioning_replays'] == 128, 'Timing work differs')
        need(all(type(row[k]) in (float, int) and math.isfinite(row[k]) and row[k] > 0 for k in ('native_ms', 'candidate_ms')), 'Invalid event duration')
    measured = rows[2:]
    def result(samples):
        native = math.fsum(r['native_ms'] for r in samples) / len(samples) / 192
        candidate = math.fsum(r['candidate_ms'] for r in samples) / len(samples) / 192
        return dict(native_ms_per_call=native, candidate_ms_per_call=candidate,
                    latency_delta_percent=(candidate / native - 1) * 100)
    return dict(all_pairs=rows, measured_pairs=12, declared_warmup_pairs=2,
        all_slow_samples_retained=True, aggregate=result(measured),
        orders={name: result([r for r in measured if r['first'] == first]) for name, first in [('AB', 0), ('BA', 1)]},
        faster_pairs=sum(r['candidate_ms'] < r['native_ms'] for r in measured),
        model_performance_assessed=False)


def loaded_images(directory, expected):
    """Read the existing post-main HSA capture, allowing distinct exact modules."""
    directory = Path(directory)
    need(set(expected) == {'parent', 'candidate'}, 'Missing expected numerical image')
    report = json.loads((directory / 'loaded-codeobjects.json').read_bytes())
    need(report['passed'] is True and type(report['memory_objects_observed']) is int
         and report['memory_objects_observed'] >= 2, 'Loaded-image capture failed')
    need(len(report['targets']) == 2 and {row['name'] for row in report['targets']} == set(expected), 'Loaded roles differ')
    result = {}
    for role in ('parent', 'candidate'):
        want = expected[role]
        pin = (directory / ('expected-' + role + '.hsaco')).read_bytes()
        actual = (directory / ('loaded-' + role + '-storage.hsaco')).read_bytes()
        entry = next(row for row in report['targets'] if row['name'] == role)
        need(pin.startswith(b'\x7fELF') and len(pin) == want['bytes'] == entry['expected_prefix_bytes'], 'Expected image extent differs')
        need(hashlib.sha256(pin).hexdigest() == want['sha256'], 'Expected image hash differs')
        need(len(pin) <= len(actual) == entry['loaded_storage_bytes'] <= 64 * 1024 * 1024
             and actual[:len(pin)] == pin, 'Loaded whole-image bytes differ')
        result[role] = dict(expected_image_sha256=want['sha256'],
            loaded_storage_sha256=hashlib.sha256(actual).hexdigest(), loaded_storage_bytes=len(actual))
    need(expected['parent']['sha256'] != expected['candidate']['sha256'], 'Numerical module roles collapsed')
    return result
