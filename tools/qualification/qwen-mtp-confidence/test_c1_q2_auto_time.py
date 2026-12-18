# SPDX-License-Identifier: MIT
"""Counterexamples for ordering, boundaries and independent phase decisions."""
from unittest import TestCase

from c1_q2_auto_time import ORDER, frequency_summary, historical_bands, score
from c1_q2_boundary import table


def samples():
    return [[dict(pp=110 if i >= 4 and arm == "default" else 100, tg=30)
             for i in range(6)] for arm in ORDER]


class AutomaticTiming(TestCase):
    def test_control_is_explicit_disable_and_default_is_the_trial(self):
        order = "ar control default default control default control control default ar".split()
        rows, checks = score(samples(), order)
        self.assertEqual(checks, dict(pp=True, tg=True))
        self.assertFalse(rows[3]["pp"]["passed"])
        self.assertEqual(rows[4]["pp"]["control"], [100]*4)
        self.assertEqual(rows[4]["pp"]["default"], [110]*4)
        self.assertIn("100.00 / 30.000 | 110.00 / 30.000 | +10.000%",
                      table(dict(timings=rows), ("control", "default")))
        for invalid in (order[:-1], ["ar", "default", "control", *order[3:]]):
            with self.assertRaises(ValueError):
                score(samples(), invalid)

    def test_neither_frontier_can_hide_a_failure_in_either_phase(self):
        for index in (4, 5):
            for phase in ("pp", "tg"):
                data = samples()
                for arm, series in zip(ORDER, data, strict=True):
                    if arm == "default":
                        series[index][phase] *= 0.8
                _, checks = score(data, ORDER)
                self.assertEqual(checks, dict(pp=phase != "pp", tg=phase != "tg"))

    def test_pairing_not_just_arm_medians(self):
        data = samples()
        for i in (3, 5):
            data[i][4]["pp"] = 99
        rows, checks = score(data, ORDER)
        self.assertGreater(rows[4]["pp"]["median_delta_pct"], 0)
        self.assertFalse(checks["pp"])
        self.assertTrue(checks["tg"])

    def test_long_reference_excludes_early_blocks_and_sums_seconds(self):
        rows = [dict(frontier=i * 2048, published=dict(pp=2048), retained=dict(pp=1024),
                     unified=dict(pp=2048 if i % 2 else 512)) for i in range(1, 129)]
        bands = historical_bands(rows)
        self.assertEqual([x["increments"] for x in bands], [2, 10, 16, 32, 64])
        self.assertEqual([x["first"] // 1024 for x in bands], [10, 14, 34, 66, 130])
        self.assertEqual(bands[-1]["last"], 262144)
        self.assertEqual(sum(b["slower"] for b in bands[1:]), 61)
        self.assertEqual(sum(b["unified_minus_published"] for b in bands[1:]), 183)
        self.assertEqual(sum(b["unified_minus_retained"] for b in bands[1:]), 61)
        with self.assertRaises(ValueError):
            historical_bands(rows[:-1] + [rows[-2]])

    def test_frequency_does_not_mix_treatments_or_fill_missing_samples(self):
        data = samples()
        costs = {}
        for i, series in enumerate(data):
            costs[i] = dict(io_by_increment=[dict(pre_token_freq_hz=[10+i, 12+i]) for _ in series])
            for point in series:
                point["pp"] = i + 1
        costs[1]["io_by_increment"][1]["pre_token_freq_hz"] = []
        data[0][0]["pp"] = 1000  # AR is outside the correlation.
        row = frequency_summary(data, costs)
        self.assertAlmostEqual(row[0]["mtp_pp_r"], 1.)
        self.assertIsNone(row[1]["mtp_pp_r"])
        self.assertIsNone(row[1]["median_hz"][1])
        self.assertTrue(all(r["mtp_pp_r"] is None for r in row[4:]))
