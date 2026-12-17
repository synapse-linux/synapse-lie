# SPDX-License-Identifier: MIT
"""Check the frozen comparison and clock boundaries without a model."""
import unittest
from mtp_waits import MS, contrast, differences, pairs, polls, summarize


def observation(name, duration, wait):
    return dict(trial=name, pp_ns=duration*MS, tg_ns=duration*MS,
                pp_wait_ns=wait*MS, exposed_ns=0)


class SameImageWaits(unittest.TestCase):
    def test_strict_share_and_gap(self):
        a = observation("a", 200, 1)
        b = observation("b", 300, 51)
        self.assertEqual(contrast(b, a, "pp"),
                         dict(fast="a", slow="b", large=True, elapsed_ns=100*MS,
                              wait_ns=50*MS, majority=False))
        c = observation("c", 300, 52)
        self.assertTrue(contrast(a, c, "pp")["majority"])
        self.assertFalse(contrast(a, c, "tg")["majority"])
        self.assertFalse(contrast(a, observation("d", 299, 89), "pp")["large"])
        self.assertFalse(contrast(a, observation("e", 240, 49), "pp")["majority"])

    def test_every_pair_inside_one_selector(self):
        runs = [observation(f"{arm}-{i}", 200+i, 10)
                for i in range(4) for arm in ("quad", "control")]
        result = list(pairs(runs, "pp"))
        self.assertEqual(len(result), 12)
        self.assertEqual(len({(v["slow"], v["fast"]) for v in result}), 12)
        for v in result:
            self.assertEqual(v["slow"][:-1], v["fast"][:-1])
        with self.assertRaisesRegex(ValueError, "selector"):
            list(pairs(runs[:-1], "pp"))

    def test_only_whole_sensor_intervals(self):
        data = [[0, 0, t*10, 0, t, 3*t, t, t+1] for t in (1, 3, 5, 7)]
        self.assertEqual(polls(data, 2, 7), dict(n=2, busy=4, hz=12, read_bytes=20))
        self.assertIsNone(polls(data, 4, 5))
        self.assertIsNone(polls(data, 5, 6)["read_bytes"])
        with self.assertRaisesRegex(ValueError, "poll order"):
            polls(data[::-1], 0, 10)

    def test_stream_and_graph_are_overlapping_intervals(self):
        ticket = dict(start=10, end=15, exposed=3, cold=2, cold_reads=1, jobs=3, blocks=8)
        call = dict(ticket=ticket, service=20, graph=14, stream=15, emitted=2,
                    timed=1, long_cold=2)
        row = summarize([call], [[0, 1, 10, 30]], [])
        self.assertEqual((row["service_ns"], row["graph_ns"], row["stream_ns"]), (20, 14, 15))
        with self.assertRaisesRegex(ValueError, "unbound interval"):
            summarize([call], [[0, 1, 11, 31]], [])

    def test_physical_offsets_can_change_only_with_explicit_report(self):
        x = dict(position=2048, emitted=2, reserved=3, drafted=1, accepted=1, offsets={1})
        self.assertEqual(differences([x], [dict(x, offsets={2})]), ([2048], []))
        with self.assertRaisesRegex(ValueError, "decode path"):
            differences([x], [dict(x, accepted=0)])

    def test_isolate_mismatched_credit_without_removing_a_run(self):
        x = dict(position=4202, emitted=2, reserved=6, drafted=1, accepted=1, offsets={1})
        _, changes = differences([x], [dict(x, reserved=8)])
        self.assertEqual(changes, [[4202, 6, 8]])
        runs = [observation(f"{arm}-{i}", 200+i, 10)
                for i in range(4) for arm in ("quad", "control")]
        credits = {r["trial"]: [] for r in runs}
        credits["quad-3"] = changes
        requests = {r["trial"]: [{1}] for r in runs}
        requests["quad-1"] = [{2}]
        tg = list(pairs(runs, "tg", credits, requests))
        self.assertEqual(len(tg), 12)
        self.assertEqual(sum(r["matched"] for r in tg), 9)
        self.assertEqual(sum(r["matched"] and r["same_reads"] for r in tg), 7)
        self.assertTrue(all(r["matched"] for r in pairs(runs, "pp", credits)))
