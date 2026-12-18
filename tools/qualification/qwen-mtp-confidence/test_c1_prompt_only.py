# SPDX-License-Identifier: MIT
"""Counterexamples for separating prompt execution from the MTP decoder."""
import unittest

from c1_prompt_only import ledger, probe


def counters(count):
    entries = [dict(phase="prefill", name=str(i), dispatch_count=count*(9 if i < 14 else 8),
                    fallback_reason=0) for i in range(20)]
    entries.extend(dict(phase="prefill", name="mtp." + name, dispatch_count=0, observed_route_mask="0")
                   for name in ("embedding", "hidden", "head.up", "head.down"))
    entries.append(dict(phase="decode", name="mtp.hidden", dispatch_count=11*count,
                        observed_route_mask="c"))
    return dict(entries=entries, supported=True, host_dispatch_observed=True,
                provider="qwen-dense", abi=2)


class PromptOnly(unittest.TestCase):
    def setUp(self):
        self.prompt = ["G01_KEY prefetch 1 1"] * 12 + ["G01_PANEL panel16 0 1", "G01_HC end"]
        self.decode = ["G01_DRAFT 0 1 10240"]

    def test_require_the_later_decode_witness(self):
        self.assertEqual(len(probe(self.prompt + self.decode, "mtp")["drafts"]), 1)
        self.assertEqual(probe(self.prompt, "ar")["drafts"], [])
        with self.assertRaises(ValueError):
            probe(self.prompt, "mtp")
        with self.assertRaises(ValueError):
            probe(self.prompt + self.decode, "ar")

    def test_reject_early_predictor_even_if_it_claims_to_be_outside(self):
        for active in (0, 1):
            with self.assertRaises(ValueError):
                probe([f"G01_DRAFT {active} 1 10240"] + self.prompt + self.decode, "mtp")
        with self.assertRaises(ValueError):
            probe(self.prompt + ["G01_DRAFT 1 1 10240"], "mtp")

    def test_reject_different_key_path_or_failed_panel(self):
        with self.assertRaises(ValueError):
            probe(["G01_KEY ordinary 1 1"] + self.prompt[1:], "ar")
        with self.assertRaises(ValueError):
            probe(self.prompt[:-2] + ["G01_PANEL panel16 0 0", "G01_HC end"], "ar")

    def test_count_all_jobs_including_warmup(self):
        self.assertEqual(ledger(counters(1), "mtp", 1), ledger(counters(2), "mtp", 2))
        for index in (-1, -2, 0):
            p = counters(2)
            p["entries"][index]["dispatch_count"] = 0 if index == -1 else 1
            with self.assertRaises(ValueError):
                ledger(p, "mtp", 2)
        p = counters(2)
        p["entries"][0]["dispatch_count"] += 1
        p["entries"][1]["dispatch_count"] -= 1
        with self.assertRaises(ValueError):
            ledger(p, "mtp", 2)
