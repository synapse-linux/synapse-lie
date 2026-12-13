# SPDX-License-Identifier: MIT
"""Counterexamples for generated RAM frontiers and the between-call witness."""
import unittest

from gdn_cache import checkpoints, verify_row
from gdn_handoff import handoff
from test_gdn_handoff import fixture


class ExportTest(unittest.TestCase):
    def test_between_call_flush_requires_a_capture_and_is_not_a_tail(self):
        events, records = fixture()
        events[-2]["ns"] += 1
        with self.assertRaises(ValueError):
            handoff(events, records, True)
        result = handoff(events, records, True, captures=[(35, 35)])
        self.assertEqual(result["flushes"], 6)
        self.assertEqual(result["narrower_flushes"], {"6": 5})
        with self.assertRaises(ValueError):
            handoff(events, records, True, captures=[(34, 35)])

    def test_export_requires_eight_independent_commits(self):
        jobs = set(range(1, 9))
        rows = [[job, 97, 2, 0] for job in sorted(jobs)]
        calls = [("decode", {}, dict(ns=10, rows=rows))]
        log = []
        for job in sorted(jobs):
            row = [[job, 97, 0, 0]]
            calls.append(("capture", dict(ns=job*10+1, rows=row), dict(ns=job*10+3, rows=row)))
            log.append(f"G01_GDN {job} {job*10+2} flush {job} 1 0 40 0 0 1")
        self.assertEqual(checkpoints(calls, jobs, log, True)[0], dict.fromkeys(jobs, 97))
        for bad in (log[:-1], log + log[:1], log[:-1] + [log[-1].replace("flush 8", "flush 1")]):
            with self.assertRaises(AssertionError):
                checkpoints(calls, jobs, bad, True)
        rows[0][2] = 1
        with self.assertRaises(AssertionError):
            checkpoints(calls, jobs, log, True)

    def test_partial_restore_is_exempt_and_computes_only_the_suffix(self):
        events = [dict(kind=kind, rows=[[9, pos, num, 0]]) for kind, pos, num in (
            ("admitted", 0, 0), ("restore_end", 97, 97), ("prefill_reused", 97, 97),
            ("prefill_begin", 97, 46), ("prefill_end", 143, 46),
            ("decode_begin", 143, 2), ("decode_end", 145, 2), ("retired", 145, 0))]
        verify_row(events, 9, 97, 143, 2)
        for bad in (events[:2]+events[3:], events[:3]+[dict(kind="cold_acquired", rows=[[9]])]+events[3:]):
            with self.assertRaises(AssertionError):
                verify_row(bad, 9, 97, 143, 2)
        events[3]["rows"][0][2] = 143
        with self.assertRaises(AssertionError):
            verify_row(events, 9, 97, 143, 2)
