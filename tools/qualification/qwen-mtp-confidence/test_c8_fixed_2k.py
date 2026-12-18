# SPDX-License-Identifier: MIT
"""Counterexamples for the short serial cohort report. These are CPU fixtures."""
from copy import deepcopy
import unittest

from c8_fixed_2k import compare_calls, order, summary, table
from c8_pairs import clocks


def trials():
    result = []
    for name in order():
        ar = "-ar-" in name
        narrow = "-mtpnarrow-" in name
        result.append(dict(name=name, calls_by_user=[128 if ar else 96]*8,
                           executor_calls=135 if ar else 103, service_ns=7_000_000_000,
                           accepted=0 if ar else 256, drafted=0 if ar else 700,
                           ns=dict(prefill=16_384_000_000, decode=(8 if narrow else 10)*10**9,
                                   wall=30_000_000_000)))
    return result


class ShortComparison(unittest.TestCase):
    def test_compare_demands_only_for_two_position_work(self):
        fixed = dict(users=[2, 4], width=2, cursor=[2064, 2062], emitted=[1, 2], target=4)
        a = dict(fixed, credit=[8, 7], pair=False)
        b = dict(fixed, credit=[6, 8], pair=True)
        self.assertEqual(compare_calls([a], [b]),
                         [dict(call=1, users=[2, 4], off=[8, 7], on=[6, 8])])
        for mutation in (dict(credit=[1, 8]), dict(credit=[9, 8]), dict(credit=[8, 1]),
                         dict(users=[4, 2]), dict(credit=[6]), dict(cursor=[2065, 2062]),
                         dict(target=3), dict(emitted=[2, 2])):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                compare_calls([a], [dict(b, **mutation)])
        # A row losing its second position cannot be offset by its neighbour gaining one.
        l = dict(a, emitted=[1, 1], credit=[1, 2], target=3)
        with self.assertRaisesRegex(ValueError, "effective credit"):
            compare_calls([l], [dict(l, credit=[2, 1])])
        one = dict(users=[1], width=1, cursor=[2110], emitted=[1], target=None, credit=[6])
        with self.assertRaisesRegex(ValueError, "effective credit"):
            compare_calls([one], [dict(one, credit=[8])])

    def test_denominators(self):
        data = summary(trials())
        self.assertEqual(len(data["phases"]["ar"]["prefill"]["rates"]), 3)
        self.assertEqual(data["phases"]["ar"]["prefill"]["pooled"], 1000)
        self.assertEqual(data["phases"]["mtp"]["decode"]["pooled"], 102.4)
        self.assertEqual(data["effects"]["decode"]["paired_pct"], [25]*4)
        self.assertIn("128.00 [128.00–128.00]", table(data))
        self.assertEqual(data["service"]["mtp"]["calls"], 4*103)

    def test_both_orders(self):
        rows = trials()
        for i in (3, 6):
            rows[i]["ns"]["decode"] = 20*10**9
        effect = summary(rows)["effects"]["decode"]
        self.assertEqual(effect["wins"], 2)
        self.assertEqual((effect["ab_pct"], effect["ba_pct"]), (25, -50))

    def test_reject_probes_missing_rows_and_drift(self):
        for name in ("q2-mtp-0-probe", "q2-mtp-2-bench"):
            rows = trials()
            rows[1]["name"] = name
            with self.assertRaisesRegex(ValueError, "order"):
                summary(rows)
        rows = trials()
        rows[-1]["accepted"] = 1
        with self.assertRaisesRegex(ValueError, "accounting"):
            summary(rows)

    def test_no_8k_denominator_or_cache_hit(self):
        sample = dict(wall_ns=17, users=8, output_tokens=1024, warmup=False,
                      diagnostics=dict(valid=True, prefill_ns=8, decode_ns=9,
                                       prefill_sizes=[dict(calls=8, tokens=16384, duration_ns=8)]))
        self.assertEqual(clocks(sample, prompt_tokens=2048)["wall"], 17)
        with self.assertRaisesRegex(ValueError, "population"):
            clocks(sample)
        for key in ("tokens", "calls", "duration_ns"):
            altered = deepcopy(sample)
            altered["diagnostics"]["prefill_sizes"][0][key] -= 1
            with self.assertRaisesRegex(ValueError, "population"):
                clocks(altered, prompt_tokens=2048)
