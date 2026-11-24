# SPDX-License-Identifier: MIT
"""Independent saved-array review for the original-F32 projection diagnostic.

No model forward, device access, timing inference or default promotion. The
owning frozen scope supplies custody of the executable, original weights,
process exit, traces and library observations. Embedded and loaded GPU images
are distinct: this reader never turns the former into proof of the latter.
"""
from array import array
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

K, GUARD = 2560, 16
ROWS = (1, 2, 4, 8, 9, 16, 32, 2048)
MODES = ('decode', 'prefill', 'batch')
SPECS = [(role, rows, mode) for role in ('router', 'alpha-beta')
         for rows in ROWS for mode in MODES]


def f32(value):
    return struct.unpack('<f', struct.pack('<f', value))[0]


def values(path, kind, count):
    size = 4 if kind == 'f' else 8
    assert sys.byteorder == 'little' and not path.is_symlink()
    assert path.is_file() and path.stat().st_size == count * size
    result = array(kind)
    with path.open('rb') as stream:
        result.fromfile(stream, count)
    assert all(math.isfinite(x) for x in result)
    return result


def input_value(row, col, rows):
    if rows > 32:
        return f32((float.fromhex('0x1.002002p0') if col == row % K else 0)
                   + (-float.fromhex('0x1.002002p-2') if col == (row + K // 2) % K else 0))
    if row == 0:
        return f32(float.fromhex('0x1.002002p0')) if col == 0 else 0.0
    bits = (((row + 1) * 2654435761) ^ ((col + 7) * 2246822519))
    bits = (bits & 0x807fffff) | 0x3f000000
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def oracle(weights, m, rows, epoch):
    """Full independent FP64 fsum; reuse references across execution regimes."""
    expected, absolute, terms = [], [], []
    for row in range(rows):
        if epoch != 1:
            indices = ((row + (1024 if epoch == 2 else 0)) % K,)
            inputs = (1.0,)
        elif rows > 32:
            indices = (row % K, (row + K // 2) % K)
            inputs = tuple(input_value(row, col, rows) for col in indices)
        elif row == 0:
            indices, inputs = (0,), (input_value(row, 0, rows),)
        else:
            indices = range(K)
            inputs = tuple(input_value(row, col, rows) for col in indices)
        for col in range(m):
            products = [float(weights[col * K + i]) * x for i, x in zip(indices, inputs)]
            expected.append(math.fsum(products))
            absolute.append(math.fsum(abs(x) for x in products))
            terms.append(len(products))
    return expected, absolute, terms


def check_array(actual, stored, expected, absolute, terms, *, exact):
    assert len(actual) == len(expected) + 2 * GUARD and len(stored) == len(expected)
    assert all(x == -7.25 for x in actual[:GUARD])
    assert all(x == -7.25 for x in actual[-GUARD:])
    maximum = 0.0
    for i, (ref, scale, count) in enumerate(zip(expected, absolute, terms)):
        got, saved = float(actual[GUARD + i]), stored[i]
        assert math.isfinite(got) and math.isfinite(saved)
        # The saved C oracle accumulates FP64 left-to-right; fsum is independent.
        double_ops = 2 * count + 1
        double_bound = double_ops * 2**-53 / (1 - double_ops * 2**-53) * scale + 4 * 2**-1074
        assert abs(saved - ref) <= double_bound
        ops = 2 * count + 1
        bound = ops * 2**-24 / (1 - ops * 2**-24) * scale + 4 * 2**-149
        difference = abs(got - ref)
        if exact:
            assert struct.pack('<f', got) == struct.pack('<f', ref)
        else:
            assert difference <= bound
        maximum = max(maximum, difference)
    return maximum


def check(root):
    read = lambda p: json.loads(p.read_bytes())
    plan = read(root / 'plan.json')
    assert plan['schema'] == 'lie.original-f32-numerical.v1'
    assert plan['model_inference'] is False and plan['performance_assessed'] is False
    assert plan['case_specs'] == [dict(role=a, rows=b, mode=c) for a, b, c in SPECS]
    built=read(root/'client-build-result.json')
    assert built['passed'] and built['GPU_masked'] and not built['numerical_GPU_units_compiled']
    assert len(built['commands'])==2 and all(x['actual_exit_code']==0 for x in built['commands'])
    assert built['embedded_images_exact'] and len(built['embedded_image_sha256'])==6
    assert built['embedded_image_sha256']==plan['expected_fixture_image_sha256']
    assert built['fixed_client_source_sha256']==plan['staged_sha256']['qwen_f32_stack_gpu.c']
    case = read(root / 'case-result.json')
    assert case['passed'] and len(case['commands']) == len(SPECS)
    inputs = read(root / 'inputs/inputs.json')
    assert inputs['passed'] and inputs['original_tensor_payload_bytes_read'] == 6236160
    assert not inputs['value_conversion'] and not inputs['full_model_hash']
    evidence, negative, total, exact = [], 0, 0, 0
    cache = {}
    for i, (role, rows, mode) in enumerate(SPECS):
        m = 513 if role == 'router' else 96
        path = root / 'inputs' / (role + '.original-f32.bin')
        raw = path.read_bytes()
        pinned = next(x for x in inputs['stacks'] if x['role'] == role)
        assert hashlib.sha256(raw).hexdigest() == pinned['sha256']
        weights = values(path, 'f', m * K)
        stem = f'{i:02d}-{role}-{rows}-{mode}'
        row = case['commands'][i]
        assert row['index'] == i and row['actual_exit_code'] == 0 and not row['timed_out']
        logs = [json.loads(line) for line in (root / (stem + '.jsonl')).read_text().splitlines()]
        assert len(logs) == 4 and logs[-1] == dict(original_F32_fixture_passed=True,
            epochs=3, body_calls=2, model_inference=False, timing_qualified=False)
        route = 1 if (mode == 'batch' and rows > 8) or (mode != 'prefill' and rows <= 8) else 5
        for epoch in range(3):
            record = logs[epoch]
            assert (record['epoch'], record['m'], record['k'], record['rows'], record['route']) == (epoch, m, K, rows, route)
            assert record['numerics_passed'] and record['guards'] and record['full_arrays_retained']
            assert record['outputs'] == m * rows and record['mismatches'] == record['nonfinite'] == 0
            key = role, rows, epoch
            if key not in cache:
                cache[key] = oracle(weights, m, rows, epoch)
            ref, absolute, terms = cache[key]
            output = root / f'{stem}-epoch{epoch}-output-with-guards.f32'
            reference = root / f'{stem}-epoch{epoch}-reference.f64'
            actual = values(output, 'f', m * rows + 2 * GUARD)
            saved = values(reference, 'd', m * rows)
            maximum = check_array(actual, saved, ref, absolute, terms, exact=epoch != 1)
            if i == 0:
                for position, value in [(GUARD, float('nan')), (0, 0.0), (GUARD, f32(actual[GUARD] + 1))]:
                    corrupt = array('f', actual);corrupt[position] = value
                    try:
                        check_array(corrupt, saved, ref, absolute, terms, exact=epoch != 1)
                    except AssertionError:
                        negative += 1
                    else:
                        raise AssertionError('Actual saved-array corruption accepted')
            total += m * rows
            if epoch != 1:
                exact += m * rows
            evidence.append(dict(case=i, epoch=epoch, outputs=m * rows,
                maximum_absolute_error=maximum,
                output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest()))
    assert negative == 9
    traces = []
    for index in plan['profiled_case_indices']:
        paths = list((root / f'trace-{index:02d}').rglob('*kernel_trace.csv'))
        assert len(paths) == 1
        with paths[0].open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert rows and all(int(x['End_Timestamp']) > int(x['Start_Timestamp']) for x in rows)
        if SPECS[index][2] == 'batch':
            assert any('SmallGemmKernel' in x['Kernel_Name'] for x in rows)
        traces.append(dict(case=index, dispatches=len(rows),
            kernel_names=sorted({x['Kernel_Name'] for x in rows}),
            trace_sha256=hashlib.sha256(paths[0].read_bytes()).hexdigest()))
    return dict(passed=True, cases=len(SPECS), epochs=len(evidence), outputs_checked=total,
        exact_basis_outputs=exact, independent_FP64_full_array_review=True,
        actual_saved_array_corruptions_refused=negative, arrays=evidence, traces=traces,
        original_tensor_payload_bytes_read=6236160, private_model_loader_exercised=False,
        loaded_code_object_bytes_verified=False, model_quality_assessed=False,
        performance_assessed=False, normal_default_changed=False, future_grant=False)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    result = dict(passed=False, plan_sha256=hashlib.sha256((root / 'plan.json').read_bytes()).hexdigest(),
                  GPU_used=False, model_inference=False, future_grant=False)
    try:
        result.update(check(root))
    except BaseException as error:
        result['error'] = repr(error)
    (root / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('arrays','traces')}))
    raise SystemExit(0 if result['passed'] else 1)
