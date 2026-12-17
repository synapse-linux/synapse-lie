# SPDX-License-Identifier: MIT
"""Counterexamples for the fixed-prompt C8 decoder comparison."""
import unittest

from c8_serial_decode import commands, ORDERS, PAIR, PACKED, WITNESS
from c8_serial_decode_result import expected_order, summary, table


def trials():
    data = []
    for name in expected_order(ORDERS):
        arm = name.split("-")[1]
        ar = arm == "ar"
        tg = dict(ar=3000, base=4000, gdn=3800, hc=3999, both=4200)[arm]
        data.append(dict(name=name, arm=arm, service_ns=tg, executor_calls=128 if ar else 96,
                         accepted=0 if ar else 256, drafted=0 if ar else 500,
                         calls_by_user=[128 if ar else 96]*8,
                         ns=dict(wall=9000, prefill=4500 if arm == "gdn" else 4000, decode=tg)))
    return data


class SerialDecode(unittest.TestCase):
    def test_orders(self):
        with self.assertRaises(ValueError):
            expected_order(["AGBH", "GBHA", "BHAG", "HAGB"])
        rows = trials()
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            summary(rows)
        with self.assertRaises(ValueError):
            summary(trials()[:-1])

    def test_phase_specific(self):
        result = summary(trials())
        effects = result["effects"]
        self.assertTrue(effects["gdn"]["decode"]["lead"])
        self.assertTrue(effects["gdn"]["prefill"]["loss"])
        self.assertEqual(effects["hc"]["decode"]["wins"], 4)
        self.assertFalse(effects["hc"]["decode"]["lead"])
        self.assertTrue(effects["both"]["decode"]["disjoint_loss"])
        self.assertEqual(result["service"]["base"]["required_cost_cut_pct"], 25)
        self.assertEqual(len(table(result).splitlines()), 7)

    def test_four_wins_required(self):
        rows = trials()
        next(r for r in rows if r["arm"] == "gdn")["ns"]["decode"] = 4000
        effect = summary(rows)["effects"]["gdn"]["decode"]
        self.assertGreater(effect["pooled_pct"], 2.16)
        self.assertFalse(effect["lead"])

    def test_counts(self):
        rows = trials()
        rows[1]["accepted"] += 1
        with self.assertRaises(ValueError):
            summary(rows)

    def test_fixed_prompt(self):
        env = {"LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16": "1", "LIE_DIAG_QWEN_Q2_MTP_C8_HC": "1", WITNESS: "0"}
        base = dict(name="q2-both-0-probe", env=env,
                    argv=["probe", "--mtp", "--tokens-file", "/a/old/tokens", "--output", "/a/old/o"])
        source = dict(work=[{}, {}, {}, {}, base], label="old",
                      retained_assets={k: dict(path=k) for k in ("probe", "bench")})
        steps = commands(source, "new")
        self.assertEqual([x["name"] for x in steps[7:]], expected_order(ORDERS))
        for step in steps[2:]:
            _, arm, _, kind = step["name"].split("-")
            self.assertEqual("--mtp" in step["argv"], arm != "ar")
            self.assertEqual(step["env"], {**env, PAIR: str(int(arm in ("gdn", "both"))),
                                            PACKED: str(int(arm in ("hc", "both"))),
                                            WITNESS: str(int(kind == "probe"))})
        self.assertNotIn(PAIR, env)
        self.assertIn("--mtp", base["argv"])
