#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Diagnose the saved failed pair without changing its frozen numerical gate."""
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import struct

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def ordered(words):
    return np.where(words & 0x80000000, ~words, words | 0x80000000).astype(np.int64)


def differences(actual, expected):
    need(actual.shape == expected.shape and actual.dtype == expected.dtype,
         'Comparison extent/type')
    need(np.isfinite(actual).all() and np.isfinite(expected).all(), 'Finite values')
    word_type = '<u4' if actual.dtype.itemsize == 4 else '<u2'
    aw, ew = actual.view(word_type), expected.view(word_type)
    delta = actual.astype(np.float64) - expected.astype(np.float64)
    if actual.dtype.itemsize == 4:
        ulp = ordered(aw) - ordered(ew)
    else:
        def half_ordered(words):
            return np.where(words & 0x8000, ~words, words | 0x8000).astype(np.int64)
        ulp = half_ordered(aw) - half_ordered(ew)
    different = aw != ew
    values, counts = np.unique(ulp, return_counts=True)
    coords = np.argwhere(different)
    first = []
    for c in coords[:12]:
        idx = tuple(c)
        first.append(dict(index=c.tolist(), actual=float(actual[idx]),
            expected=float(expected[idx]), actual_bits=int(aw[idx]),
            expected_bits=int(ew[idx]), signed_ULP=int(ulp[idx]),
            absolute_error=float(abs(delta[idx]))))
    return dict(values=int(actual.size), different_bits=int(np.count_nonzero(different)),
        max_abs_error=float(np.max(np.abs(delta))),
        max_abs_ULP=int(np.max(np.abs(ulp))),
        signed_ULP_histogram={str(int(v)): int(c) for v, c in zip(values, counts)},
        first_mismatches=first,
        numerator_unit_error_max=float(np.max(np.abs(np.ldexp(delta, 19)))),
        difference_by_last_dimension_mod16=[int(np.count_nonzero(different[..., c::16]))
                                            for c in range(16)])


def main():
    plan = json.loads((HERE/'window-plan.json').read_text())
    expected_plan = (HERE/'window-plan.sha256').read_text().strip()
    need(sha(HERE/'window-plan.json') == expected_plan, 'Frozen plan SHA')
    run = HERE/plan['label']
    strong = json.loads((run/'strong-closure.json').read_text())
    for name, expected in strong['artifact_hashes'].items():
        path = ROOT/plan['local_inputs'][name] if name == 'fixture' else run/name
        need(sha(path) == expected, 'Collected artifact SHA: '+name)
    need(not strong['passed'] and
         json.loads((HERE/'verification.json').read_text())['external_passed'],
         'Retained workload failure and external retirement')
    spec = importlib.util.spec_from_file_location('frozen_review', run/'review-attention-fixed-shape.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    case = reader.CASES[0]
    padded, qcount, kcount = reader.shape(case)
    with gzip.open(run/'arrays.bin.gz', 'rb') as stream:
        need(reader.read_exact(stream, 8) == b'LIEAQF02', 'Archive magic')
        header = struct.unpack('<8Q', reader.read_exact(stream, 64))
        need(header == (*case, 0, qcount, kcount, reader.G), 'Exact first case/epoch')
        arrays = [reader.read_arrays(stream, case) for _ in range(2)]
        need(stream.read(1) == b'', 'Exactly one retained pair; no invented later cases')
    a, b = arrays
    need(all(np.array_equal(x, y) for x, y in zip(a, b, strict=True)), 'Full native/candidate parity')
    rows, position, bank, rope = case
    for arm in arrays:
        for data in arm[:2]:
            need(np.all(data[:reader.G] == reader.Q_SENTINEL) and
                 np.all(data[-reader.G:] == reader.Q_SENTINEL), 'Q/gate outer guard')
            need(np.all(data[reader.G:-reader.G].reshape(24, padded, 256)[:, rows:, :]
                        == reader.Q_SENTINEL), 'Q/gate full row tail')
        begin, end = reader.G+position*512, reader.G+(position+rows)*512
        for data in arm[2:]:
            need(np.all(data[:begin] == 0x7e55) and np.all(data[end:] == 0x7e55),
                 'Full KV prefix/tail/outer guards')
    reference = reader.literal_reference(run/'literal-reference.bin')
    need(sha(run/'literal-reference.bin') ==
         'c4de97febd6f565c4c44009ba01cfcd34f523a7d61fb230620d2cd908d736337',
         'Independent literal C17 reference')
    raw = reference[bank, bank][np.arange(rows) % 3]
    q, gate = [v[reader.G:-reader.G].view('<f4').reshape(24, padded, 256)[:, :rows, :]
               for v in a[:2]]
    expected_gate = np.ldexp(raw[:, 1:48:2, :].astype('<f4'), -19).transpose(1, 0, 2)
    expected_v = np.ldexp(raw[:, 50:52, :].astype('<f4'), -19).reshape(rows, 512).astype('<f2')
    values = a[3][begin:end].view('<f2').reshape(rows, 512)
    keys = a[2][begin:end].view('<f2').reshape(rows, 2, 256).transpose(1, 0, 2)
    gate_result = differences(gate, expected_gate)
    v_result = differences(values, expected_v)
    # This is the unchanged failing gate, not a replacement accepting the error.
    try:
        reader.check_arrays(a, b, reference, case, 0)
    except ValueError as error:
        original_refusal = str(error)
    else:
        raise ValueError('Original frozen gate unexpectedly accepted')
    need(original_refusal == 'Literal exact gate mismatch', 'Original refusal identity')
    records = [json.loads(line) for line in (run/'fixture.jsonl').read_text().splitlines()]
    need(records[-1]['passed'] is False and not any(x.get('timing') for x in records),
         'Failed workload retained; no speed samples')
    graphs = [x for x in records if x.get('graph')]
    need(len(graphs) == 2, 'Both real graph launches')
    for arm, graph in enumerate(graphs):
        need(graph['rows'] == rows and graph['arm'] == arm and
             graph['arguments'] == 12 and graph['argument_bytes'] == 160 and
             graph['descriptor_bytes'] == 72 and graph['grid'] == [8,52,1] and
             graph['block'] == [256,1,1], 'Actual launch surface')
        need(graph['symbol'] == plan['graph_symbols']['candidate' if arm else 'native'],
             'Exact selected graph symbol')
    image_hashes = []
    for role in ('parent', 'candidate'):
        actual, expected = run/('loaded-'+role+'-storage.hsaco'), run/('expected-'+role+'.hsaco')
        need(actual.read_bytes() == expected.read_bytes(), 'Full loaded image: '+role)
        image_hashes.append(sha(actual))
    need(image_hashes[0] == image_hashes[1], 'Both symbols in the same complete image')
    per_class = [differences(gate[:, t, :].copy(), expected_gate[:, t, :].copy())
                 for t in range(3)]
    out = dict(analysis_completed=True, workload_passed=False,
        full_seven_case_qualification_passed=False, numerical_gate_changed=False,
        performance_assessed=False, model_inference=False, quality_assessed=False,
        plan_sha256=expected_plan, artifact_hashes_verified=len(strong['artifact_hashes']),
        source_sha256=sha(Path(__file__)), observed_pairs=1, planned_pairs=14,
        case=list(case), epoch=0, native_candidate_all_array_bits_equal=True,
        all_guards_and_untouched_prefixes_checked=True, loaded_image_sha256=image_hashes[0],
        graphs_verified=2, frozen_gate_refusal=original_refusal,
        gate=gate_result, values=v_result, gate_classes=per_class,
        periodic_gate_bits=all(np.array_equal(gate[:, t::3, :],
            np.broadcast_to(gate[:, t:t+1, :], gate[:, t::3, :].shape)) for t in range(3)),
        query_FP64_max_abs_error=float(np.max(np.abs(q.astype(np.float64)-reader.normalized(reference, case, 0, False)))),
        keys_FP64_max_abs_error=float(np.max(np.abs(keys.astype(np.float64)-reader.normalized(reference, case, 0, True)))),
        query_keys_errors_diagnostic_only=True, future_grant=False)
    with (HERE/'failed-pair-analysis.json').open('x') as stream:
        json.dump(out, stream, indent=2); stream.write('\n')
    print(json.dumps({k:v for k,v in out.items() if k not in ('gate','values','gate_classes')}, sort_keys=True))
    print(json.dumps(dict(gate={k:v for k,v in gate_result.items() if k != 'first_mismatches'},
                         values={k:v for k,v in v_result.items() if k != 'first_mismatches'})))


if __name__ == '__main__':
    main()
