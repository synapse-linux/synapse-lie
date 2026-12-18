# SPDX-License-Identifier: MIT
import unittest

from c1_long_quad import ARMS, ORDERS, decode_accounting, geometry, verify_order


class FirstBlockTest(unittest.TestCase):
    def test_executors_and_elapsed_time_must_reconcile(self):
        job = dict(decode_calls=68, output_tokens=128, decode_ns=990, checkpoint_decode_ns=1000)
        service = dict(scope="completed_executor_calls", calls=68, tokens=128, duration_ns=990)
        self.assertEqual(decode_accounting(job, service), dict(executor_ns=990, outside_calls_ns=10))
        for field, value in (("calls", 128), ("tokens", 127), ("duration_ns", 1000), ("scope", "wall")):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "accounting"):
                decode_accounting(job, {**service, field: value})
        with self.assertRaisesRegex(ValueError, "accounting"):
            decode_accounting(dict(job, checkpoint_decode_ns=989), service)

    def test_only_the_expected_attention_grid_may_change(self):
        def grid(width):
            return [("attention", (width, 2048, 1, 256, 1, 1))]*12 + [("other", (width, 1, 1, 32, 1, 1))]
        control = geometry(grid(2048), 2048)
        candidate = grid(1536)
        self.assertNotEqual(control, geometry(candidate, 1536))
        candidate[-1] = grid(2048)[-1]
        self.assertEqual(control, geometry(candidate, 1536))
        with self.assertRaisesRegex(ValueError, "count"):
            geometry(candidate[1:], 1536)
        with self.assertRaisesRegex(ValueError, "shape"):
            geometry(candidate, 2048)
        candidate[0] = ("attention", (1536, 2048, 1, 128, 1, 1))
        with self.assertRaisesRegex(ValueError, "shape"):
            geometry(candidate, 1536)

    def test_arms_and_order_are_pinned_per_model(self):
        for label in ORDERS:
            order = "ABBABAAB" if label.startswith("q2") else "BAABABBA"
            work = [dict(name=f"timing-{label}-{ARMS[ch == 'B']}-{'abcd'[i//2]}")
                    for i, ch in enumerate(order)]
            verify_order(label, work, ORDERS, arms=ARMS)
            work[0], work[1] = work[1], work[0]
            with self.assertRaisesRegex(ValueError, "order"):
                verify_order(label, work, ORDERS, arms=ARMS)
