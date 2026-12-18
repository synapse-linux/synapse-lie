# SPDX-License-Identifier: MIT
"""Fixed-build parity, phase ordering and population checks."""
import copy
import unittest

from c8_modes import controls, names, summarize, table


def cohort():
    result = []
    for name in names():
        _, mode, rep, arm = name.split("-")
        speculative = mode == "mtp"
        result.append(dict(name=name, logical="q2-"+mode, arm=arm, rep=rep,
                           identical=8, matching_counts=8, peak_cpu_mc=99000,
                           scalar_attention={"scalar_dense":96}, outputs=list(range(8)),
                           ns=dict(prefill=110 if speculative else 100, decode=10, wall=135),
                           calls_by_user=[96 if speculative else 128]*8, dispatches=96 if speculative else 128,
                           accepted=256 if speculative else 0, drafted=400 if speculative else 0))
    return result


def fixture():
    work = [dict(name="preflight-bench")]
    for name in names():
        args = ["bench", "--output", name+".jsonl"]
        if "-mtp-" in name:
            args.append("--mtp")
        work.append(dict(name=name, argv=args, env={"COHORT":"1"}))
    return dict(label="control", assets=dict(bench=dict(path="bench")), work=work,
                tokens_sha256="fixture", model_assets={}, proof={}, device={}, boot_id="test",
                expected={}, storage={}, cpu_limit_mc=100000, minimum_available_memory_bytes=1000)


class FixedBuild(unittest.TestCase):
    def test_equal_output_break_even_and_signed_rates(self):
        d = summarize(cohort())
        stats = d["phases"]["prefill"]
        self.assertTrue(stats["disjoint_loss"])
        self.assertEqual([x > 0 for x in stats["first_minus_second_pct"]], [False, True, True, False])
        self.assertAlmostEqual(stats["pooled_pct"], -100/11)
        costs = d["decode_cost"]
        self.assertEqual(costs["mtp"]["rows"]+costs["mtp"]["accepted"], 4096)
        self.assertEqual(costs["break_even_ms"], costs["mtp"]["mean_ms"])
        self.assertIn("MTP → AR", table(d))
        self.assertIn("AR → MTP", table(d))

    def test_consistent_sign_is_insufficient_if_ranges_touch(self):
        c = cohort()
        c[-1]["ns"]["prefill"] = 110
        c[-2]["ns"]["prefill"] = 120
        result = summarize(c)["phases"]["prefill"]
        self.assertTrue(all(x < 0 for x in result["paired_pct"]))
        self.assertFalse(result["disjoint_loss"])
        self.assertAlmostEqual(result["ar"]["spread_pct"], 10)

    def test_reject_partial_population_or_different_work(self):
        c = cohort()
        for case in (c[1:], c[1:]+c[:1], c[:4]*2):
            with self.assertRaises(ValueError):
                summarize(case)
        for k, value in (("matching_counts", 7), ("peak_cpu_mc", 100001), ("outputs", [1]*8),
                         ("scalar_attention", {}), ("accepted", 255), ("rep", "b")):
            changed = copy.deepcopy(c)
            changed[0][k] = value
            with self.assertRaises(ValueError):
                summarize(changed)

    def test_same_binary_options_and_input(self):
        old = fixture()
        controls(old, copy.deepcopy(old))
        for effect in ("env", "flag", "model", "boot", "order", "output", "binary"):
            new = copy.deepcopy(old)
            if effect == "env":
                new["work"][2]["env"]["X"] = "1"
            elif effect == "flag":
                new["work"][1]["argv"].remove("--mtp")
            elif effect == "model":
                new["model_assets"]["q2"] = 3
            elif effect == "boot":
                new["boot_id"] = "other"
            elif effect == "order":
                new["work"][1:3] = reversed(new["work"][1:3])
            elif effect == "output":
                new["work"][1]["argv"][2] = "wrong"
            elif effect == "binary":
                new["assets"]["bench"]["path"] = "other"
            with self.assertRaises(ValueError):
                controls(old, new)
