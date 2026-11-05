# SPDX-License-Identifier: MIT
"""Inspect all saved first-failure outputs; never qualify a failed comparison."""
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


p = read(H / 'window-plan.json')
run = H / p['label']
v, external = read(H / 'verification.json'), read(H / 'external-check.json')
strong, release = read(run / 'strong-closure.json'), read(run / 'release.json')
assert v['passed'] is False and v['external_passed'] and external['passed']
assert sha(run / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
assert sha(run / 'release.json') == v['release_sha256'] == external['release_sha256']
assert len(external['scans']) == 2 and all(not row['owned_pids'] and not row['kfd'] and not any(row['groups'].values()) for row in external['scans'])
for name, digest in strong['artifact_hashes'].items():
    assert sha(run / name) == digest, name
case = run / 'numerical'
assert read(case / 'fixture-exit.json')['actual_exit_code'] == 1
events = [json.loads(line) for line in (case / 'fixture.stdout.jsonl').read_text().splitlines()]
assert len(events) == 1 and not events[0]['complete'] and events[0]['records'] == 1 and events[0]['cases'] == 0
assert events[0]['closed'] and events[0]['archive_closed'] and events[0]['timed_complete_arrays'] == 0
sys.path.insert(0, str(ROOT / 'tools/qualification'))
import hc_up_subwave_arrays as reader
assert sha(ROOT / 'tools/qualification/hc_up_subwave_arrays.py') == p['staged_sha256']['hc_up_subwave_arrays.py']
loaded = reader.loaded_images(case, p['child_plans']['numerical']['loaded_images'])
with gzip.open(case / 'arrays.bin.gz', 'rb') as source:
    assert source.read(8) == b'LIEHCUSW'
    header = struct.unpack('<16Q', source.read(128))
    assert header[:7] == (0, 0, 0, 0, 4, 1, 1)
    assert header[7:11] == tuple(reader.INPUT_COUNTS) and header[11:14] == tuple(reader.COUNTS) and header[14:] == (0, 0)
    def array(dtype, count):
        n = np.dtype(dtype).itemsize * count
        raw = source.read(n)
        assert len(raw) == n
        return np.frombuffer(raw, dtype=dtype)
    inputs = [array('<u2' if index == 0 else '<f4', count) for index, count in enumerate(reader.INPUT_COUNTS)]
    native, candidate = [], []
    for count in reader.COUNTS:
        native.append(array('<f4', count))
        candidate.append(array('<f4', count))
    assert source.read(1) == b''
origin = 4
differences = []
for role, (a, b, payload) in enumerate(zip(native, candidate, reader.PAYLOADS, strict=True)):
    assert np.isfinite(a).all() and np.isfinite(b).all()
    assert (a[:origin] == np.float32(-83.125)).all() and (b[:origin] == np.float32(-83.125)).all()
    assert (a[origin + payload:] == np.float32(-83.125)).all() and (b[origin + payload:] == np.float32(-83.125)).all()
    indices = np.flatnonzero(a.view('<u4') != b.view('<u4'))
    differences.append(dict(role=role, different_elements=len(indices),
                            first_index=int(indices[0]) if len(indices) else None,
                            first_native_bits=int(a.view('<u4')[indices[0]]) if len(indices) else None,
                            first_candidate_bits=int(b.view('<u4')[indices[0]]) if len(indices) else None,
                            maximum_absolute_difference=float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max())))
assert [row['different_elements'] for row in differences] == [200, 0, 6706]
reader.operand_pattern(inputs, 0)
weights = inputs[0][origin:origin + 10240 * 320].view('<f2').astype(np.float32).reshape(10240, 320)
low = inputs[1][origin:origin + 320]
# For this retained dyadic case, every product/sum is an integer multiple of
# 2^-24 with absolute sum below2^16,so binary64 evaluates each f32-FMA input
# exactly (at most40 significant bits),before the explicit binary32 rounding.
assert np.abs(weights).max() < 32 and np.abs(low).max() < 4
assert np.array_equal(np.ldexp(weights.astype(np.float64), 16), np.rint(np.ldexp(weights.astype(np.float64), 16)))
assert np.array_equal(np.ldexp(low.astype(np.float64), 8), np.rint(np.ldexp(low.astype(np.float64), 8)))
partials = np.zeros((10240, 32), dtype=np.float32)
lanes = np.arange(32)
for step in range(3):
    selected = lanes if step < 2 else lanes[:16]
    for component in range(4):
        indices = step * 128 + selected * 4 + component
        partials[:, selected] = (weights[:, indices].astype(np.float64) * low[indices].astype(np.float64)
                                 + partials[:, selected].astype(np.float64)).astype(np.float32)
for offset in (16, 8, 4, 2, 1):
    partials = (partials + partials[:, lanes ^ offset]).astype(np.float32)
reference = partials[:, 0]
reference_bits = reference.view('<u4')
observed = {name: values[2][origin:origin + 10240] for name, values in [('native', native), ('candidate', candidate)]}
tree_checks = {name: dict(matching_rows=int(np.count_nonzero(reference_bits == value.view('<u4'))),
                           differing_rows=int(np.count_nonzero(reference_bits != value.view('<u4'))),
                           max_abs_difference=float(np.abs(reference.astype(np.float64) - value.astype(np.float64)).max()))
               for name, value in observed.items()}
expected, bounds = reader.fp64_outputs(inputs, origin)
fp64 = {}
for name, values in [('native', native), ('candidate', candidate)]:
    fp64[name] = []
    for slot in range(3):
        value = values[slot][origin:origin + reader.PAYLOADS[slot]].astype(np.float64)
        error = np.abs(value - expected[slot])
        fp64[name].append(dict(rows=len(error), rows_within_existing_bound=int(np.count_nonzero(error <= bounds[slot])),
                              max_abs_error=float(error.max())))
out = dict(diagnostic_data_verified=True, numerical_comparison_passed=False,
           GPU_case_exit_code=1, qualified_numerical_cases=0, operator_performance_assessed=False,
           model_inference=False, quality_assessed=False, loaded_images=loaded,
           complete_first_record=True, original_input_pattern_verified=True, output_guards_unchanged=True,
           output_differences=differences, declared_order_f32_tree_comparison=tree_checks,
           existing_FP64_formula_bounds=fp64, no_numeric_tolerance_changed=True,
           source_sha256=sha(Path(__file__)), plan_sha256=sha(H / 'window-plan.json'),
           strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256'],
           GPU_work_remaining=False, future_grant=False)
(H / 'first-failure-diagnosis.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out), flush=True)
