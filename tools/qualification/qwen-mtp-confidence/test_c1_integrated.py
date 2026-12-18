# SPDX-License-Identifier: MIT
import unittest

from c1_integrated import ARMS, CANDIDATE, CONTROL, DENSE, ORDERS, SWITCH, holdout, selection, verify_order


class Integrated(unittest.TestCase):
    def test_only_automatic_q2_mtp_changes(self):
        for label in ORDERS:
            other = CONTROL if label.endswith("mtp") else DENSE
            expected = CANDIDATE if label == "q2-mtp" else other
            self.assertEqual(selection(label, "default"), (expected, {}))
            knob = "0" if label == "q2-mtp" else "1"
            self.assertEqual(selection(label, "control"), (other, {SWITCH: knob}))
        with self.assertRaises(ValueError):
            selection("q4-ar", "fallback")

    def test_keep_first_uses_and_reverse_order(self):
        first = ["control-a", "default-a", "default-b", "control-b"]
        second = ["default-c", "control-c", "control-d", "default-d"]
        steps = [dict(name="timing-q2-mtp-" + arm) for arm in first + second]
        verify_order("q2-mtp", steps)
        for malformed in (steps[1:], steps[::-1], steps[:4] + steps[:4]):
            with self.assertRaises(ValueError):
                verify_order("q2-mtp", malformed)

    def test_holdout_worst_pair_and_median(self):
        gate = {"max_tg_loss_pct": 2}
        def job(pp=1000, tg=1000):
            return dict(checkpoint_prefill_ns=pp, checkpoint_decode_ns=tg)
        jobs = {arm: [job(), job()] for arm in ARMS}
        self.assertTrue(holdout(jobs, gate, 2)["timing_pass"])
        jobs["default"] = [job(tg=1030), job(tg=970)]
        self.assertFalse(holdout(jobs, gate, 2)["timing_pass"])
        jobs["default"] = [job(pp=1050), job()]
        self.assertFalse(holdout(jobs, gate, 2)["timing_pass"])
        for invalid in ([job()], [job(), job(pp=float("nan"))], [job(tg=0), job()]):
            jobs["default"] = invalid
            with self.assertRaises(ValueError):
                holdout(jobs, gate, 2)
