# SPDX-License-Identifier: MIT
import copy
import unittest

from c1_ssm_frontier import ARMS, SWITCH, paired_work, references
from c1_ssm_model import ORDERS


def schedule():
    steps = []
    for label, sequence in ORDERS.items():
        def add(prefix, arm, suffix):
            name = prefix + label + "-" + arm + suffix
            opts = {SWITCH: "1"} if arm == "panel" else {}
            steps.append(dict(name=name, env=opts, timeout_s=90,
                              argv=["bench", "--ctx-alloc", "262273", "--output", name+".jsonl"]))

        for i, letter in enumerate(sequence):
            add("timing-", ARMS[letter == "B"], "-" + "abcd"[i//2])
        for arm in ARMS:
            add("trace-", arm, "")
    return steps


class PanelScreen(unittest.TestCase):
    def test_match_reference_history_only_through_first_difference(self):
        a = dict(model_assets={"qwen_q2": "original"}, tokens_sha256="same",
                 archived_outputs={"q2": list(range(128))},
                 expected_counts={"q2-mtp": [78, 57, 71]})
        b = copy.deepcopy(a)
        b["archived_outputs"]["q2"][10] = 15
        b["expected_counts"]["q2-mtp"] = [83, 60, 68]
        self.assertEqual(references(a, b)["common_output_prefix"], 10)
        self.assertEqual(references(a, b)["release_counts"], [83, 60, 68])
        self.assertEqual(references(a, a)["common_output_prefix"], 128)
        for field in ("tokens_sha256", "model_assets"):
            with self.assertRaises(ValueError):
                references(a, {**b, field: None})
        with self.assertRaises(ValueError):
            references(a, dict(b, archived_outputs={"q2": [1]}))

    def test_isolate_switch_in_timed_and_diagnostic_arms(self):
        original = schedule()
        paired_work(original)
        for i, field, value in ((1, "env", {}), (1, "argv", ["bench", "--ctx-alloc", "4096"]),
                                (8, "env", {SWITCH: "0"}), (9, "timeout_s", 120),
                                (19, "env", {SWITCH: "1", "LIE_DIAG_F32_LONG_QUAD": "1"})):
            with self.subTest(i=i, field=field), self.assertRaises(ValueError):
                altered = copy.deepcopy(original)
                altered[i][field] = value
                paired_work(altered)

    def test_complete_order_required(self):
        steps = schedule()
        for bad in (steps[:-1], steps+[steps[0]], [steps[1], steps[0], *steps[2:]]):
            with self.assertRaises(ValueError):
                paired_work(bad)
