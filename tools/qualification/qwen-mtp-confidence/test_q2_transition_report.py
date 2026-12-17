# SPDX-License-Identifier: MIT
import unittest

from q2_transition_report import compare, decisions
from q2_resume_report import handoffs


def stream():
    # Two step groups followed by one tail. No real token generation.
    return [[1, 0, 2, 0, 2048, 8, 2, 1, 0, 0, 1, 0, 1, 1, 2050, [0, 1]],
            [2, 0, 1, 0, 2050, 8, 1, 0, 0, 1, 0, 2, 0, 0, 2051, [2]]]


def recorded():
    rows = stream()
    for i in range(3, 128):
        rows.append([i, 0, 1, 0, 2048+i, min(8, 128-i), 2 if i < 127 else 1,
                     0, 1, 1, 0, i, int(i < 127), 0, 2049+i, [i]])
    return {"case": (4096, 0, [rows])}


class TransitionReport(unittest.TestCase):
    def test_real_handoff_needs_the_previous_predictor_base(self):
        steps = stream()
        steps[1][6], steps[1][8], steps[1][12] = 2, 1, 1
        marker = [2048, 2050, 2048, 1, 1, 0]
        event, = handoffs([steps], [3], True, [marker])
        self.assertEqual((event["user"], event["offset"], event["accepted"]), (3, 2, 0))
        for i in range(len(marker)):
            wrong = marker.copy()
            wrong[i] ^= 1
            with self.assertRaisesRegex(ValueError, "rewind witness"):
                handoffs([steps], [3], True, [wrong])
        with self.assertRaisesRegex(ValueError, "wrong handoff"):
            handoffs([steps], [3], False, [])

    def test_clipped_and_initial_single_do_not_exercise_resume(self):
        steps = stream()
        steps[1][5] = 1
        self.assertEqual(handoffs([steps, steps[1:]], [0, 1], True, []), [])
        steps[1][5] = 8
        with self.assertRaisesRegex(ValueError, "wrong handoff"):
            handoffs([steps], [3], True, [])

    def test_only_first_nonclipped_single_changes(self):
        inputs = list(decisions(recorded()))
        widths = [args[6] for args, _ in inputs]
        with self.assertRaisesRegex(ValueError, "missing proposal"):
            compare(inputs, widths)
        widths[1] = 2
        result = compare(inputs, widths)
        self.assertEqual(result["changed"], 1)
        self.assertEqual(result["changes"][0]["offset"], 2)
        with self.assertRaises(ValueError):
            compare(inputs, widths[:-1])
        widths[-1] = 2
        with self.assertRaisesRegex(ValueError, "unexpected width"):
            compare(inputs, widths)

    def test_bad_trace(self):
        for field in (8, 9, 10):
            cases = recorded()
            cases["case"][2][0][1][field] ^= 1
            with self.assertRaises(ValueError):
                list(decisions(cases))

    def test_output_mismatch(self):
        cases = recorded()
        cases["other"] = recorded()["case"]
        cases["other"][2][0][1][-1] = [7]
        with self.assertRaisesRegex(ValueError, "different output"):
            list(decisions(cases))
