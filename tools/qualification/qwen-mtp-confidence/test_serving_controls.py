# SPDX-License-Identifier: MIT
"""Small, synthetic negative controls for the G01.C receipt readers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import serving_controls as controls
import serving_metrics as metrics
import serving_pairs as pairs
import serving_images as images


def event(kind, *jobs, at=0, size=0):
    return dict(kind=kind, rows=[[job, at, size, 0] for job in jobs])


def staggered():
    peers = range(1, 7)
    out = []

    def decode(n):
        for kind in ("decode_begin", "decode_end"):
            out.append(event(kind, *range(1, n+1)))

    for job in range(1, 9):
        if job == 7:
            decode(6)
        out.extend([event("admitted", job), event("cold_acquired", job)])
        previous = 0
        for pos in ([47] if job in peers else [512, 1024, 1536, 1916]):
            out.append(event("prefill_begin", job, at=previous, size=pos-previous))
            out.append(event("prefill_end", job, at=pos, size=pos-previous))
            previous = pos
        out.append(event("cold_released", job))
        if job > 6:
            decode(job)
    return out + [event("retired", j) for j in range(1, 9)]


def ram():
    out = []
    for job, frontier, chunks in [(1, 0, [512, 512, 512, 317, 64]), (2, 1917, []),
                                  (3, 1853, [13, 64]), (4, 0, [512, 512, 512, 317, 64])]:
        if frontier:
            out.append(event("prefill_reused", job, at=frontier, size=frontier))
        else:
            out.append(event("cold_acquired", job))
        for tokens in chunks:
            out.append(event("prefill_begin", job, at=frontier, size=tokens))
            frontier += tokens
            out.append(event("prefill_end", job, at=frontier, size=tokens))
        if job in (1, 4):
            out.append(event("cold_released", job, at=frontier))
    return out


class ServingControls(unittest.TestCase):
    def test_only_cold_warmup_may_lack_a_reader_sample(self):
        final = dict(available=True, timing_valid=True, io_outstanding=0, tickets=0,
                     wait_scope="overlaps_compute", submitted=14, bound=14, consumed=14,
                     discarded=0, io_failures=0, prepared_bytes=42127360, consumed_bytes=42127360,
                     discarded_bytes=0, read_calls=1935, read_bytes=619200, cache_hits=13881,
                     observed_wait_ns=5000000000)
        first = dict.fromkeys(final, 0)
        trial = dict(warmup=True, repetition=0, initial=dict(preparation=first), final=dict(preparation=final))
        self.assertEqual(pairs.preparation(trial)["read_calls"], 1935)
        for field in ("tickets", "io_failures", "discarded_bytes", "read_bytes"):
            altered = dict(trial, final=dict(preparation=dict(final, **{field: 1})))
            with self.assertRaises(ValueError):
                pairs.preparation(altered)
        with self.assertRaisesRegex(ValueError, "baseline"):
            pairs.preparation(dict(trial, warmup=False, repetition=1))

    def test_prepared_clocks(self):
        requests = [dict(case=k, timings=dict(prefill_scope="prepared_phase_elapsed",
                                              prefill_ms=0.012345)) for k in metrics.CLIENTS]
        self.assertEqual(pairs.split_prefill(requests, 8*12345), [12345]*8)
        with self.assertRaisesRegex(ValueError, "overlap"):
            pairs.split_prefill(requests, 8*12345-1)

    def test_device_entry_multiplicity(self):
        x = ("function", "descriptor", 100)
        y = ("new_kernel", "new_descriptor", 112)
        before = {"shared": (x, x), "old": (x,)}
        now = {"shared": (x, x), "replacement": (x,), "added": (y,)}
        self.assertEqual(images.reconcile(before, now)["renamed"], {"old": "replacement"})
        for altered in (dict(now, shared=(x,)), dict(now, shared=(y, y)), dict(now, another=(x,))):
            with self.assertRaises(ValueError):
                images.reconcile(before, altered)

    def test_adjacent_counterbalance(self):
        def cell(rate):
            return dict(medians=dict(tg=rate), ranges=dict(tg=[rate-1, rate+1]))
        for order, values in (("ABBA", [100, 96, 95, 100]), ("BAAB", [96, 100, 100, 95])):
            report = pairs.paired(list(map(cell, values)), order)
            self.assertEqual(report["direction"]["tg"], "below")
            self.assertAlmostEqual(report["median_pair_change_pct"]["tg"], -4.5)
        for values in ([100, 95, 105, 100], [100, 98, 97, 100]):
            report = pairs.paired(list(map(cell, values)), "ABBA")
            self.assertEqual(report["direction"]["tg"], "unresolved")
        with self.assertRaises(ValueError):
            pairs.paired([], "BAAB")

    def test_return_intervals(self):
        data = [dict(ns=1, **event("decode_end", *range(1, 7), size=94)),
                event("admitted", 7),
                dict(ns=4000001, **event("decode_end", *range(1, 7), size=2)),
                dict(ns=7000001, **event("decode_end", 7, 8, size=48))]
        intervals = controls.peer_intervals(data)
        self.assertEqual(intervals["peer_itl_ms"]["p50"], 0)
        self.assertEqual(intervals["peer_itl_ms"]["p99"], 4)
        self.assertEqual(intervals["peer_nonempty_ms"]["count"], 6)
        self.assertEqual(controls.tails([0, 4])["p50"], 2)
        with self.assertRaisesRegex(ValueError, "return counts"):
            controls.peer_intervals(data[:-1])

    def test_owner(self):
        logs = staggered()
        self.assertEqual(controls.staggered(logs, "cold-exclusive")["chunks"], "AAAABBBB")
        i = logs.index(event("prefill_end", 7, at=512, size=512)) + 1
        for row in (event("cold_released", 7), event("prefill_begin", 8), event("decode_begin", 1)):
            with self.assertRaises(ValueError):
                controls.staggered(logs[:i]+[row]+logs[i:], "cold-exclusive")

    def test_resume_required(self):
        logs = [row for row in staggered() if len(row["rows"]) != 7]
        with self.assertRaisesRegex(ValueError, "resume"):
            controls.staggered(logs, "cold-exclusive")

    def test_loss(self):
        with TemporaryDirectory() as work:
            folder = Path(work)
            row = dict(serial=1, clock_valid=True, ns=1, status=0)
            end = dict(finished=True, mode=2, records=1, dropped=0, pending=0, exact=1)
            for record, footer in ((row, dict(end, dropped=1)), (dict(row, serial=2), end)):
                (folder/"fixture.trace.jsonl").write_text(json.dumps(record)+"\n"+json.dumps(footer))
                with self.assertRaises(ValueError):
                    controls.events_for(folder, "fixture", "cold-exclusive")

    def test_partial_needs_prior_reuse(self):
        logs = ram()
        self.assertEqual(controls.reuse(logs)["computed"][3], [13, 64])
        i = logs.index(event("prefill_reused", 3, at=1853, size=1853))
        with self.assertRaisesRegex(ValueError, "suffix"):
            controls.reuse(logs[:i]+logs[i+1:])

    def test_phase_scope(self):
        def sample(t, scope):
            return dict(throughput=dict(decode=dict(duration_ns=t, tokens=t, valid=True,
                                                    failed_calls=0, scope=scope)))
        scope = metrics.SCOPES["decode"]
        trial = dict(initial=sample(100, scope), final=sample(772, scope))
        self.assertEqual(metrics.phase(trial, "decode", 672)["duration_ns"], 672)
        trial["final"] = sample(772, "per_row")
        with self.assertRaisesRegex(ValueError, "phase"):
            metrics.phase(trial, "decode", 672)

    def test_ranges(self):
        def group(a, b):
            return dict(medians=dict(value=(a+b)/2), ranges=dict(value=[a, b]))
        for candidate, result in ((group(1, 2), "below"), (group(2, 3), "overlap"), (group(5, 6), "above")):
            item = metrics.compare(group(3, 4), candidate)
            self.assertEqual(item["value"]["relation"], result)
