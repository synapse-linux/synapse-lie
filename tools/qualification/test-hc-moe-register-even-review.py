# SPDX-License-Identifier: MIT
import copy
import importlib.util
import math
import struct
import unittest
from unittest import mock
from pathlib import Path

path = Path(__file__).with_name('review-hc-moe-register-even.py')
spec = importlib.util.spec_from_file_location('register_even_review', path)
review = importlib.util.module_from_spec(spec)
spec.loader.exec_module(review)


def records():
    rows = []
    for i in list(range(8)) + [9, 10, 11, 8]:
        row = dict(case=i, rows=review.ROWS[i], used=1 if i == 0 else 32 if i == 1 else 10,
                   seed=139 + i * 617, zero=i == 2, continuations=2,
                   array_pairs=8, exact=True, gate_stride=513)
        if i >= 9:
            row['graph_fixture'] = True
        rows.append(row)
    rows += [{'invalid_bindings_refused': 26}]
    rows += [dict(graph_variant=i, kernel_nodes=1) for i in range(2)]
    rows += [dict(graph_replay=i, complete_arrays_exact=True,
                  changed_inputs=True, continuations=2) for i in range(3)]
    rows += [dict(timed_output_round=i, complete_arrays_exact=True,
                  matches_saved_continuation=True) for i in range(8)]
    rows += [dict(timing_round=j, warmup=j < 2, register_even=bool((j + i) & 1),
                  calls=2, milliseconds=2.0) for j in range(8) for i in range(2)]
    rows += [dict(passed=True, cases=12, array_pairs=96, negative_controls=96,
                  model_inference=False)]
    return rows


class Review(unittest.TestCase):
    def test_protocol_and_slow_sample(self):
        rows = records()
        next(r for r in rows if r.get('timing_round') == 4 and
             r['register_even'])['milliseconds'] = 20.0
        cases, result = review.protocol(rows)
        self.assertEqual(len(cases), 12)
        self.assertEqual(result['samples_ms']['candidate'][2], 10.0)
        self.assertEqual(result['discarded_samples'], 0)

    def test_reject_changed_scope(self):
        mutations = [
            ('graph_variant', 0, 'kernel_nodes', 2),
            ('graph_replay', 1, 'changed_inputs', False),
            ('graph_replay', 2, 'continuations', 1),
            ('case', 9, 'seed', 139),
            ('case', 10, 'rows', 2047),
            ('case', 11, 'graph_fixture', False),
            ('case', 7, 'gate_stride', 257),
            ('case', 7, 'array_pairs', 4),
            ('timing_round', 0, 'warmup', False),
            ('timing_round', 3, 'calls', 1),
            ('timing_round', 4, 'milliseconds', float('nan')),
            ('timing_round', 5, 'register_even', 1),
        ]
        for key, value, field, changed in mutations:
            with self.subTest(field=field, case=value):
                rows = records()
                next(r for r in rows if r.get(key) == value)[field] = changed
                with self.assertRaises(AssertionError):
                    review.protocol(rows)
        for key in ('graph_replay', 'timing_round', 'case'):
            rows = records()
            rows.pop(next(i for i, r in enumerate(rows) if key in r))
            with self.assertRaises(AssertionError):
                review.protocol(rows)

    def test_fp64_discriminates_joint_corruption(self):
        case = dict(seed=139 + 2 * 617, used=10, zero=True)
        row = {0: [0.0] * review.numeric.D, 1: [1000.0] * 4,
               2: [0] * review.numeric.D, 3: [0.0] * 12}
        self.assertGreater(review.numeric.fp64(case, {0: row})['witness_values'], 20000)
        for slot, at, value in ((0, 13, 0.01), (1, 1, 1100.0),
                                (2, 2051, 0x3c00), (3, 11, 0.01)):
            wrong = copy.deepcopy(row)
            wrong[slot][at] = value
            with self.assertRaises(AssertionError):
                review.numeric.fp64(case, {0: wrong})

    def test_fp64_actual_gate_stride(self):
        # One analytic shared row distinguishes gate513 from gate257.
        # This is a CPU oracle fixture, not model forward or GPU evidence.
        def values(index, kind, _seed):
            if kind == 2:
                return 1.0
            if kind == 3:
                return -0.25 if index == 513 else 0.25 if index == 257 else 0.0
            return 0.0
        residual = 0.25 / (1 + math.exp(4))
        scale = 1 / math.sqrt(residual * residual + 1e-6)
        half = struct.unpack('<H', struct.pack('<e', residual * scale))[0]
        row = {0: [residual] * review.numeric.D, 1: [scale] * 4,
               2: [half] * review.numeric.D, 3: [0.0] * 12}
        case = dict(seed=0, used=1, zero=False, gate_stride=513)
        with mock.patch.object(review.numeric, 'value', values):
            self.assertGreater(review.numeric.fp64(case, {1: row})['witness_values'], 20000)
            with self.assertRaises(AssertionError):
                review.numeric.fp64(dict(case, gate_stride=257), {1: row})
            legacy_residual = 0.25 / (1 + math.exp(-4))
            legacy_scale = 1 / math.sqrt(legacy_residual * legacy_residual + 1e-6)
            legacy_half = struct.unpack('<H', struct.pack('<e', legacy_residual * legacy_scale))[0]
            legacy = {0: [legacy_residual] * review.numeric.D, 1: [legacy_scale] * 4,
                      2: [legacy_half] * review.numeric.D, 3: [0.0] * 12}
            historical = dict(seed=0, used=1, zero=False)
            self.assertGreater(review.numeric.fp64(historical, {1: legacy})['witness_values'], 20000)


if __name__ == '__main__':
    unittest.main()
