# SPDX-License-Identifier: MIT
import copy
import json
from pathlib import Path
import tempfile
import unittest

from c1_ssm_walk import jobs, rates
from c1_ssm_walk_trace import blocks, contrast, costs, reconcile, signature, verify_route


def row(symbol, width, n):
    return dict(Kernel_Name="qwen::"+symbol+"()", Grid_Size_X=width, Grid_Size_Y=1, Grid_Size_Z=1,
                Workgroup_Size_X=256, Workgroup_Size_Y=1, Workgroup_Size_Z=1,
                Agent_Id=1, Queue_Id=2, Stream_Id=3, Start_Timestamp=10*n, End_Timestamp=10*n+7,
                Dispatch_Id=n)


class FrontierGate(unittest.TestCase):
    def test_sealed_review_counts_only_literal_symbols(self):
        symbol = "DenseF16SsmGrid4VectorWindowKernel"
        rows = [row(symbol+"<256, 128>", 4096, 1), row(symbol, 4096, 2)]
        route = dict(panel=2, quad=0, launches=2)
        original = dict(route, panel=1)
        self.assertEqual(reconcile(rows, route, original), dict(literal=1, templated=1))
        self.assertEqual(reconcile(rows, route, route, counts_templates=True),
                         dict(literal=1, templated=1))
        with self.assertRaisesRegex(ValueError, "disagreement"):
            reconcile(rows, route, original, counts_templates=True)
        for field in ("panel", "quad", "launches"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "disagreement"):
                reconcile(rows, route, {**original, field: 99})
        with self.assertRaisesRegex(ValueError, "disagreement"):
            reconcile(rows[:1], route, dict(route, panel=0))

    def test_per_frontier(self):
        gate = dict(max_tg_loss_pct=2, improving_pairs=3, median_pp_gain_pct=0.1,
                    median_later_loss_pct=1, max_later_loss_pct=3)
        samples = [dict(base=dict(pp=100, tg=100), joint=dict(pp=102, tg=100)) for _ in range(4)]
        self.assertTrue(rates(samples, gate, True)["timing_pass"])
        samples[0]["joint"]["pp"] = 96
        self.assertTrue(rates(samples, gate, True)["timing_pass"])
        self.assertFalse(rates(samples, gate, False)["timing_pass"])
        for sample in samples:
            sample["joint"]["pp"] = 98.9
        self.assertFalse(rates(samples, gate, False)["timing_pass"])
        for sample in samples:
            sample["joint"]["pp"] = 100
        self.assertTrue(rates(samples, gate, False)["timing_pass"])
        self.assertFalse(rates(samples, gate, True)["timing_pass"])
        samples[3]["joint"]["tg"] = 97
        self.assertFalse(rates(samples, gate, False)["timing_pass"])
        with self.assertRaises(ValueError):
            rates(samples[1:], gate, True)

    def test_physical_ids_counts_and_replay(self):
        output = [list(range(n, n+128)) for n in range(4)]
        counts = [[83, 60, 68]]*4
        calls = [dict(event="job", mtp_drafted_tokens=83, mtp_accepted_tokens=60, decode_calls=68,
                      output_ids=ids, checkpoint_capture_ns=0, checkpoint_restore_ns=42)
                 for ids in output]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"jobs.jsonl"

            def write(rows):
                path.write_text("".join(json.dumps(r)+"\n" for r in rows))

            write(calls)
            self.assertEqual(len(jobs(path, True, output, counts)), 4)
            for field, change in (("output_ids", [0]*128), ("mtp_drafted_tokens", 82),
                                  ("mtp_accepted_tokens", 59), ("decode_calls", 69)):
                altered = copy.deepcopy(calls)
                altered[-1][field] = change
                write(altered)
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "drift"):
                    jobs(path, True, output, counts)
            write(calls[:-1])
            with self.assertRaisesRegex(ValueError, "count"):
                jobs(path, True, output, counts)

    def test_embedding_pairs_and_clock_order(self):
        rows = [row("EmbedKernel", 2048*256, 1), row("Compute", 256, 2), row("EmbedKernel", 256, 3)]
        (body, span), = blocks(rows, 1)
        self.assertEqual((len(body), span), (2, 20))
        for field, val in (("Dispatch_Id", 1), ("Queue_Id", 5), ("Start_Timestamp", 16),
                           ("End_Timestamp", 20)):
            broken = copy.deepcopy(rows)
            broken[1][field] = val
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "ambiguous"):
                list(blocks(broken, 1))
        with self.assertRaisesRegex(ValueError, "embedding"):
            list(blocks(rows, 4))

    def test_initial_selector_cannot_escape(self):
        for name in ("DenseF16SsmGrid4VectorWindowKernel", "AttentionScalarHeadQuadScatterAr",
                     "HcMixDeferredSsmPanelKernel"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "first-block"):
                verify_route([row(name, 1536, 1)], "q2-ar", True, 2)

    def test_grid_identity_and_accounting(self):
        a = [row("Compute", 256, 2), row("Second", 256, 3)]
        b = [row("Compute", 512, 2), row("Second", 256, 3)]
        b[0]["End_Timestamp"] -= 3
        lhs = dict(**costs(a, 21), signature=signature(a))
        rhs = dict(**costs(b, 19), signature=signature(b))
        delta = contrast(lhs, rhs)
        self.assertFalse(delta["same_launches"])
        self.assertEqual(delta["symbol_delta_ns"], {"Compute": -3, "Second": 0})
        self.assertEqual(delta["gap_delta_ns"], 1)
        self.assertEqual(delta["span_delta_ns"], -2)
        rhs["gaps_ns"] += 1
        with self.assertRaisesRegex(ValueError, "unreconciled"):
            contrast(lhs, rhs)


if __name__ == "__main__":
    unittest.main()
