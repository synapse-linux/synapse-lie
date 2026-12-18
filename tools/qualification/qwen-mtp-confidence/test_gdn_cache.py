# SPDX-License-Identifier: MIT
"""Counterexamples for generated RAM and SSD frontiers and the between-call witness."""
import unittest

from gdn_cache import checkpoints, disk_counters, disk_exports, paired_counts, verify_row
from gdn_handoff import handoff
from gdn_serving import finish_writes
from test_gdn_handoff import fixture


class ExportTest(unittest.TestCase):
    def test_follow_up_writes_are_identified_per_session(self):
        trace = [dict(kind="admitted", rows=[[job]]) for job in range(16)]
        positions = [96, 93, 89, 85, 81, 77, 73, 69]
        for job, pos in enumerate(positions):
            for index, frontier in [(job, pos), (job+8, pos+27), (job+8, pos+43)]:
                trace.append(dict(kind="capture_end", rows=[[index, frontier, 0, 0]]))
        finish_writes(trace, positions, 24)
        with self.assertRaises(ValueError):
            finish_writes(trace, positions, 23)
        trace[-1]["rows"][0][0] -= 1
        with self.assertRaises(ValueError):
            finish_writes(trace, positions, 24)

    def test_terminal_exports_require_one_shared_last_batch(self):
        terminal = dict(enumerate((96, 93, 89, 85, 81, 77, 73, 69), 1))
        jobs = set(terminal)
        rows = [[job, pos, 2, 0] for job, pos in terminal.items()]
        calls = [("decode", {}, dict(ns=10, rows=rows))]
        log = []
        for job, pos in terminal.items():
            row = [[job, pos, 0, 0]]
            calls.append(("capture", dict(ns=job*10+1, rows=row), dict(ns=job*10+3, rows=row)))
            log.append(f"G01_GDN {job} {job*10+2} flush {job} 1 0 40 0 0 1")
        self.assertEqual(checkpoints(calls, jobs, log, True, terminal=terminal)[0], terminal)
        with self.assertRaises(AssertionError):
            checkpoints(calls, jobs, log, True)
        with self.assertRaises(AssertionError):
            checkpoints(calls, jobs, log, True, terminal={**terminal, 8: 70})
        with self.assertRaises(AssertionError):
            checkpoints(calls, jobs, log[:-1], True, terminal=terminal)
        for group in (rows, rows[1:]):
            interrupted = calls[:2] + [("decode", {}, dict(ns=15, rows=group))] + calls[2:]
            with self.assertRaises(AssertionError):
                checkpoints(interrupted, jobs, log, True, terminal=terminal)

    def test_count_proposals_per_row_even_when_the_cohort_shrinks(self):
        calls = [("decode", {}, dict(rows=[[1, 41, 1, 0], [2, 42, 2, 0]])),
                 ("decode", {}, dict(rows=[[2, 44, 2, 0]]))]
        self.assertEqual(paired_counts(calls, [1, 2]), {1: 0, 2: 2})
        calls[-1][2]["rows"][0][2] = 3
        with self.assertRaises(AssertionError):
            paired_counts(calls, [1, 2])

    def test_ssd_wait_does_not_change_the_producing_width(self):
        rows = [[job, 97, 2, 0] for job in range(1, 9)]
        calls = [("decode", {}, dict(ns=10, rows=rows)),
                 ("decode", {}, dict(ns=12, rows=[[1, 99, 2, 0]]))]
        row = [[2, 97, 0, 0]]
        calls.append(("capture", dict(ns=15, rows=row), dict(ns=18, rows=row)))
        log = ["G01_GDN 1 16 flush 2 1 0 40 0 0 1"]
        with self.assertRaises(AssertionError):
            checkpoints(calls, {2}, log, True)
        self.assertEqual(disk_exports(calls, {2}, log, True)[2],
                         dict(producing_widths=[8], deferred_exports=1))
        with self.assertRaises(AssertionError):
            disk_exports(calls, {2}, [], True)
        rows[1][1] = 95
        with self.assertRaises(AssertionError):
            disk_exports(calls, {2}, log, True)

    def test_ssd_needs_drained_writes_and_all_eight_reads(self):
        middle = dict(enabled=True, quota_bytes=3072 << 20, pending=0, staging_bytes=0,
                      errors=0, cancelled=0, evictions=0, skipped=0, disk_bytes=800,
                      writes=8, entries=8, hits=0, read_bytes=0)
        final = dict(middle, hits=8, read_bytes=800, read_ns=123)
        disk_counters(middle, final)
        for field in ("pending", "skipped", "errors", "entries", "writes"):
            with self.assertRaises(AssertionError):
                disk_counters(dict(middle, **{field: 1}), final)
        for field in ("hits", "read_bytes", "read_ns"):
            with self.assertRaises(AssertionError):
                disk_counters(middle, dict(final, **{field: 0}))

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
        disk = events[:1] + events[2:]
        verify_row(disk, 9, 97, 143, 2, disk=True)
        with self.assertRaises(AssertionError):
            verify_row(events, 9, 97, 143, 2, disk=True)
        with self.assertRaises(AssertionError):
            verify_row(disk, 9, 97, 143, 2)
        for bad in (events[:2]+events[3:], events[:3]+[dict(kind="cold_acquired", rows=[[9]])]+events[3:]):
            with self.assertRaises(AssertionError):
                verify_row(bad, 9, 97, 143, 2)
        events[3]["rows"][0][2] = 143
        with self.assertRaises(AssertionError):
            verify_row(events, 9, 97, 143, 2)
