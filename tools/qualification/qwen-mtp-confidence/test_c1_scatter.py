# SPDX-License-Identifier: MIT
import unittest

from c1_integrated import verify_order
from c1_scatter import ORDERS, selection, verify_images


class Scatter(unittest.TestCase):
    def test_each_mode_keeps_its_own_load_schedule(self):
        for model in ("q2", "q4"):
            for mode, old, new in (("ar", "DenseDpp", "ScatterAr"), ("mtp", "ScorePrefetch", "Scatter")):
                label = model + "-" + mode
                self.assertEqual(selection(label, "control"),
                                 ("AttentionScalarHeadQuad" + old, {"LIE_DIAG_F32_SCORE_SCATTER": "0"}))
                self.assertEqual(selection(label, "default"), ("AttentionScalarHeadQuad" + new, {}))
        for label, arm in (("q2", "default"), ("q4-ar", "fallback")):
            with self.assertRaises(ValueError):
                selection(label, arm)

    def test_four_pairs_in_opposite_orders(self):
        for label in ORDERS:
            arms = ["control", "default"]
            if label.startswith("q4"):
                arms.reverse()
            steps = [dict(name=f"timing-{label}-{arms[a]}-{k}")
                     for k, pair in zip("abcd", ("01", "10", "10", "01")) for a in map(int, pair)]
            verify_order(label, steps, ORDERS)
            for bad in (steps[:4], steps[::-1], steps[:4] + steps[:4]):
                with self.assertRaises(ValueError):
                    verify_order(label, bad, ORDERS)

    def test_reject_replaced_control_or_fixture(self):
        old = {str(k): str(k) for k in range(28)}
        new, evidence, fixtures = {}, {}, {}
        for mode in ("ar", "mtp"):
            fixture = fixtures[mode] = {"isa": {}}
            for arm in ("control", "candidate"):
                name = selection("q2-" + mode, "default" if arm == "candidate" else arm)[0]
                symbol = name + "EPKf"
                new[symbol] = name
                if arm == "control":
                    old[symbol] = name
                evidence[mode + "-" + arm] = dict(symbol=symbol, code_sha256=name)
                fixture["isa"][arm] = dict(symbol=symbol, text_sha256=name)
        previous = dict(shared_attention_image="base", functions_sha256=old)
        current = dict(reference_attention_image="base", matched_attention_functions=30,
                       functions_sha256={**old, **new}, symbol_evidence=evidence)
        verify_images(previous, current, fixtures)
        for key in ["0", *new]:
            changed = dict(current, functions_sha256={**current["functions_sha256"], key: "changed"})
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_images(previous, changed, fixtures)
