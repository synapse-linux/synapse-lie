# SPDX-License-Identifier: MIT
"""Offline failure controls for the fixed 2K comparison."""
import unittest

from c1_q4_mtp_quad import capacity, commands, phase_io, read_interval


class Q4FirstBlock(unittest.TestCase):
    def test_only_traces_get_limits_and_parent_is_immutable(self):
        parent = dict(label="previous", work=[
            dict(name="timing-q2-mtp-control-a", argv=["previous/bench"]),
            dict(name="timing-q4-ar-control-a", argv=["previous/bench"]),
            dict(name="timing-q4-mtp-control-a", argv=["previous/bench"]),
            dict(name="trace-q4-mtp-quad", argv=["/opt/rocm/bin/rocprofv3", "previous/bench"])])
        steps = commands(parent, "new", ["limit"])
        self.assertEqual([x["argv"] for x in steps],
                         [["new/bench"], ["limit", "/opt/rocm/bin/rocprofv3", "new/bench"]])
        self.assertEqual(parent["work"][-1]["argv"], ["/opt/rocm/bin/rocprofv3", "previous/bench"])
        parent["work"][-1]["argv"][0] = "unbounded"
        with self.assertRaisesRegex(ValueError, "profiler"):
            commands(parent, "new", ["limit"])

    def test_leave_out_the_two_uncertain_io_boundaries(self):
        samples = [[i, size, i*i, 1, None, None] for i, size in enumerate([0, 3, 5, 5, 5, 5, 6])]
        self.assertEqual(read_interval(samples, 5), dict(start_ms=3, end_ms=5, read_bytes=16))
        self.assertIsNone(read_interval(samples[:4], 5))
        self.assertIsNone(read_interval(samples, 2))
        samples[-1][2] = 0
        with self.assertRaisesRegex(ValueError, "regressing counters"):
            read_interval(samples, 5)
        samples[-1][2] = None
        with self.assertRaisesRegex(ValueError, "sample layout"):
            read_interval(samples, 5)

    def test_move_all_slack_to_either_side_and_exclude_straddling_samples(self):
        ms = 1_000_000
        samples = [[i, 5 if i < 12 else 6, i*i, 1, None, None] for i in range(16)]
        result = phase_io(samples, 5, ms, 16*ms, 5*ms, 6*ms)
        self.assertEqual(result["slack_ns"], ms)
        self.assertEqual(result["prefill"], dict(samples=3, first_ms=3, last_ms=5, read_bytes=16))
        self.assertEqual(result["decode"], dict(samples=4, first_ms=8, last_ms=11, read_bytes=57))
        self.assertEqual(result, phase_io(samples[:12], 5, ms, 13*ms, 5*ms, 6*ms))
        self.assertIsNone(phase_io(samples[::4], 5, ms, 16*ms, 5*ms, 6*ms)["prefill"])

    def test_reject_inconsistent_clocks_or_missing_ready_record(self):
        ms = 1_000_000
        with self.assertRaisesRegex(ValueError, "impossible phase bounds"):
            phase_io([], 5, ms, 12*ms-1, 5*ms, 6*ms)
        samples = [[i, 0, i*i, 1, None, None] for i in range(12)]
        with self.assertRaisesRegex(ValueError, "outside ready"):
            phase_io(samples, 5, ms, 13*ms, 5*ms, 6*ms)

    def test_budget_includes_scratch_and_frozen_campaign_cap(self):
        policy = dict(min_free_bytes=300 << 30, max_run_bytes=80 << 20, stores=0, ssd_max_bytes=0,
                      profiler_scratch_bytes=8 << 20, campaign_limit_bytes=28 << 30)
        initial = dict(available_bytes=(300 << 30) + (88 << 20), logical_bytes=0,
                       profiler_bytes=0, profiler_limit_bytes=8 << 20, remaining_bytes=80 << 20,
                       closeout_bytes=4 << 20, min_free_bytes=300 << 30, campaign_limit_bytes=28 << 30,
                       campaign_headroom_bytes=0, campaign_bytes=(28 << 30) - (88 << 20))
        self.assertEqual(capacity(policy, initial)[2], "--fsize=8388608:8388608")
        for change in (dict(profiler_bytes=1), dict(campaign_headroom_bytes=-1),
                       dict(campaign_bytes=1), dict(available_bytes=initial["available_bytes"]-1)):
            with self.assertRaises(ValueError):
                capacity(policy, dict(initial, **change))
