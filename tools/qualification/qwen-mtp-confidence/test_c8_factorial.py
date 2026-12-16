# SPDX-License-Identifier: MIT
"""Counterbalanced C8 controls and selection thresholds on synthetic clocks."""
import copy
import unittest

import c8_factorial as f


def fixture():
    arms = [1000, 980, 1002, 960]
    return [dict(name=name, logical="q2-mtp", arm="bench", peak_cpu_mc=90000,
                 identical=8, matching_counts=8, outputs=list(range(8)), calls_by_user=[88]*8,
                 accepted=320, drafted=640, scalar_attention={"dense":96},
                 ns=dict(prefill=arms[mask], decode=500, wall=1800))
            for name, mask in zip(f.NAMES, f.ORDER, strict=True)]


class C8FactorialTest(unittest.TestCase):
    def test_reverse_labels_and_pooled_denominators(self):
        rows = fixture()
        rows[6]["ns"]["prefill"] = 984
        result = f.summarize(rows)
        group = result["groups"]["Panel16"]["prefill"]
        self.assertEqual(group["rates"], [65536e9/980, 65536e9/984])
        self.assertEqual(group["pooled"], 65536e9/982)
        self.assertNotEqual(group["median"], group["pooled"])
        effects = result["effects"]
        self.assertTrue(effects["Off to Panel16"]["further_validation"])
        self.assertFalse(effects["Off to HC"]["further_validation"])
        self.assertTrue(effects["Off to Both"]["further_validation"])
        self.assertAlmostEqual(effects["HC to Both"]["prefill"]["pooled_pct"], 100*(1002/960-1))
        self.assertAlmostEqual(effects["Panel16 to Both"]["prefill"]["pooled_pct"], 100*(982/960-1))

    def test_screen_refuses_a_bad_half_or_tg(self):
        for first, last, tg in ((950, 1000, 500), (990, 990, 500), (980, 980, 510)):
            rows = fixture()
            rows[1]["ns"].update(prefill=first, decode=tg)
            rows[6]["ns"].update(prefill=last, decode=tg)
            self.assertFalse(f.summarize(rows)["effects"]["Off to Panel16"]["further_validation"])

    def test_unmatched_rows(self):
        for change in (dict(peak_cpu_mc=100001), dict(matching_counts=7), dict(identical=7),
                       dict(accepted=319), dict(scalar_attention={}), dict(logical="q2-ar"),
                       dict(outputs=[-1]*8), dict(name=f.NAMES[1])):
            rows = fixture()
            rows[-1].update(change)
            with self.assertRaises(ValueError):
                f.summarize(rows)
        with self.assertRaises(ValueError):
            f.summarize(fixture()[1:])

    def test_reject_confounded_work(self):
        preflight = {"name":"preflight-bench"}
        ref = dict(argv=["/base/bench", "--output", "/base/orig.jsonl", "--mtp"], env={"F":"1"})
        prior = dict(label="base", tokens_sha256="X", model_assets={}, boot_id="B", expected={},
                     storage={}, cpu_limit_mc=100000, minimum_available_memory_bytes=1000, work=[preflight, ref])
        plan = dict(prior, label="next", orders=[0,1,3,2,2,3,1,0], work=[preflight])
        for name, mask in zip(f.NAMES, plan["orders"], strict=True):
            flags = {f.FLAGS[0]:str(mask % 2), f.FLAGS[1]:str(mask // 2)}
            plan["work"].append(dict(name=name, argv=["/next/bench", "--output", "/next/"+name+".jsonl", "--mtp"],
                                     env={"F":"1", **flags}))
        self.assertEqual(len(f.controls(prior, plan)), 8)
        for key in ("F", f.FLAGS[0], f.FLAGS[1]):
            changed = copy.deepcopy(plan)
            changed["work"][5]["env"][key] = "2"
            with self.assertRaises(ValueError):
                f.controls(prior, changed)
        plan["work"][2]["argv"].pop()
        with self.assertRaises(ValueError):
            f.controls(prior, plan)
