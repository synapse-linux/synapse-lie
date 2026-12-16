# SPDX-License-Identifier: MIT
"""CPU-only trace fixtures. Never report these durations as measurements."""
import unittest

import c8_dispatch as d


def fixture(mtp):
    gdn = [d.FUSED, d.DENSE] if mtp else [d.PANEL, d.PROJECTION]
    hc = ["RoutedQ2HalfStorageKernel", d.FENCE if mtp else d.RESUME, d.DOWN, d.DEFER]
    q4, q8 = d.PRODUCERS
    def producer(symbol):
        return [symbol, d.DOWN, d.PRODUCERS[symbol]]
    leaves = gdn*36 + hc*46 + producer(q8 if mtp else q4)*46 + producer(q8)*2
    # Two additional down projections lie outside the measured adjacent groups.
    leaves.extend([d.DOWN, d.DOWN])
    return [(i, s, 1, 1, i, 7) for i, s in enumerate(leaves, 1)]


class TraceTest(unittest.TestCase):
    def test_selects_only_immediate_dense(self):
        for mtp in (True, False):
            with self.subTest(mtp=mtp):
                rows = fixture(mtp) + [(5000, d.DENSE, 1, 1000, 5000, 7)]
                result = d.costs(rows)
                self.assertEqual(result["panel"], not mtp)
                self.assertEqual(result["resume"], not mtp)
                self.assertEqual(result["ns"], dict(recurrence=36, projection=36, residual=138, producer=144))

    def test_invalid_chains(self):
        for index, field, value in ((1, 1, d.DENSE), (1, 5, 9), (1, 4, 1),
                                     (73, 1, d.FENCE), (72, 1, "Other"), (300, 1, d.RESTORE)):
            with self.subTest(index=index, field=field):
                rows = fixture(False)
                row = list(rows[index])
                row[field] = value
                rows[index] = tuple(row)
                with self.assertRaises(ValueError):
                    d.costs(rows)

    def test_mixed_decode_and_prefill(self):
        chunk = [("EmbedKernel", 524288)] + [(r[1], 1) for r in fixture(True)]
        chunk += [("EmbedKernel", 256), (d.RESTORE, 786432)]
        records = chunk*32 + [(d.RESTORE, 786432)]*4
        rows = [(i, s, x, 1, i, 7) for i, (s, x) in enumerate(records, 1)]
        witness = dict(chunks=32, total=len(rows), counts={d.RESTORE:36})
        self.assertEqual(d.analyze(rows, witness, 1)["restores"], 36)
        for bad, changed, rejected in ((rows, witness, 2), (rows[:-1], witness, 1),
                                        (rows[1:] + rows[:1], witness, 1),
                                        (rows, dict(witness, counts={d.FUSED:1149}), 1)):
            with self.assertRaises(ValueError):
                d.analyze(bad, changed, rejected)

    def test_anonymous_template(self):
        symbol = "void foo::(anonymous namespace)::DenseF16GdnPanel16InputKernel<2>(float*)"
        self.assertEqual(d.name(dict(Kernel_Name=symbol)), d.PROJECTION)
