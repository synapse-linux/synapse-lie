# SPDX-License-Identifier: MIT
import unittest

from c1_first_down import check_arm, totals
from c1_task_replay import TASKS


class DownTests(unittest.TestCase):
    def test_selects_first_layer_exactly_once_per_fixture(self):
        for arm, compact in (("a", 1), ("b", 0)):
            marks = [f"G01_FIRST_DOWN {compact} 1"] * 3
            check_arm(marks, arm)
            for bad in (marks[1:], marks + marks, marks[:2] + [f"G01_FIRST_DOWN {compact} 0"]):
                with self.assertRaises(ValueError):
                    check_arm(bad, arm)

    def test_separate_clocks(self):
        timing = dict(valid=True, prefill_scope="prepared_phase_elapsed", scope="synchronous_executor_calls",
                      prefill_ms=100, decode_ms=35)
        data = {t: dict(status=200, output=dict(lie_timings=timing.copy())) for t in TASKS}
        self.assertEqual(totals(data), dict(prefill_ms=300, decode_ms=105))
        for field, value in (("valid", False), ("prefill_ms", float("nan")), ("decode_ms", 0),
                             ("scope", "end_to_end")):
            data[TASKS[0]]["output"]["lie_timings"] = dict(timing, **{field: value})
            with self.assertRaises(ValueError):
                totals(data)
