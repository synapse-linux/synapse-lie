# SPDX-License-Identifier: MIT
from pathlib import Path
import unittest
from unittest.mock import patch

from choice_review import GEN, ORDER, SWITCH, commands, decode_score, id_hash, validate_score
from choice_result import compare, isolate
from compare_frontiers import check_receipts
import choice_stage
import screen


def score(logit, token=11):
    first, second = (11, 1789) if logit >= 0 else (1789, 11)
    return [5, 0, first, first, second, max(logit, 0), min(logit, 0), 8,
            logit, 0, -3, -5, token, logit, "b"*64]


def example(logit):
    slots = [score(logit)]
    ids = [slots[0][2]] * GEN
    return dict(tokens=12288, output=id_hash(ids), scores=slots), ids


class TestChoices(unittest.TestCase):
    def test_retirement_does_not_turn_a_failed_phase_into_success(self):
        for error, submit, phases in (("failed", "0", {"review": 0}),
                                      (None, "1", {"review": 0}),
                                      (None, "0", {"review": 1}),
                                      (None, "0", {"probe": 1, "review": 0})):
            with patch("compare_frontiers.audit_receipts", return_value=({}, error, submit, phases)):
                with self.assertRaisesRegex(ValueError, "phase exits"):
                    check_receipts(Path("."), "plan", ())

    def test_float_printed_above_double_normalizer(self):
        row = score(34.5330811)
        row[7] = 34.53308105756733
        self.assertLess(row[7], row[5])
        parsed = decode_score(row)
        self.assertEqual(parsed[5], 34.5330810546875)
        validate_score(parsed, 5, 0, 11, 11)
        parsed[7] = parsed[5]-1e-10
        with self.assertRaisesRegex(ValueError, "invalid logits"):
            validate_score(parsed, 5, 0, 11, 11)
        row[5] += 1e-9
        with self.assertRaisesRegex(ValueError, "float round trip"):
            decode_score(row)

    def test_isolation_and_scope(self):
        phases = commands(Path("/test/run"), "q4")
        self.assertEqual([x["name"] for x in phases], ["preflight-bench", *ORDER])
        for i, phase in enumerate(phases[1:]):
            args, env = phase["argv"], phase["env"]
            self.assertNotIn("--mtp", args)
            self.assertNotIn("--ar-frontier-details", args)
            self.assertEqual(args[args.index("--ctx-max")+1], "12288" if i in (2, 3) else "20480")
            self.assertEqual(env.get("G01_ONLY_LATE_CHUNK"), {2: "5", 3: "6"}.get(i))
            self.assertEqual(env.get(SWITCH), None if i in (0, 5) else "1")
            self.assertEqual(env["LIE_BENCH_FORCE_SNAPSHOT"], "1")

    def test_score_requires_correct_choice_and_shared_target(self):
        row = score(-1)
        validate_score(row, 5, 0, 1789, 11)
        for column, value in ((0, 6), (1, 1), (2, 11), (4, 1789), (7, -1), (8, float("nan")),
                              (9, -2), (10, 2), (12, 0), (13, -2), (14, "broken")):
            wrong = row.copy()
            wrong[column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate_score(wrong, 5, 0, 1789, 11)

    def test_choice_direction_and_history(self):
        a, x = example(2)
        b, y = example(-1)
        report = compare(a, b, x, y)
        self.assertEqual(report["first_index"], 0)
        self.assertEqual(report["log_odds_first_over_second"], [2, -1])
        self.assertEqual(report["nll_change"], 3)
        self.assertIsNone(compare(a, a, x, x)["first_index"])
        y[0] = 11
        with self.assertRaisesRegex(ValueError, "paired histories"):
            compare(a, b, x, y)
        y[:8] = x[:8]
        b["output"] = id_hash(y)
        with self.assertRaisesRegex(ValueError, "outside"):
            compare(a, b, x, y)

    def test_factorial_effects_condition_on_the_other_block(self):
        rows = {k: [example(1)[0] for _ in range(5)]+[example(value)[0]] for k, value in
                zip(("base-a", "fifth", "sixth", "trial-a"), (2, 0, 1, -3))}
        split = isolate(rows)
        self.assertEqual(split["fifth_effect"], [-2, -4])
        self.assertEqual(split["sixth_effect"], [-1, -3])
        self.assertEqual(split["interaction"], -2)
        rows["sixth"][4] = example(-1)[0]
        with self.assertRaisesRegex(ValueError, "fifth block"):
            isolate(rows)

    def test_excess_storage_is_rejected(self):
        ws = screen.load(choice_stage.stage)
        self.assertEqual(ws.LABEL, choice_stage.LABEL)
        self.assertEqual(ws.policy()["max_run_bytes"], 64 << 20)
        self.assertEqual(ws.INVENTORY, 30064769414)
        sizes = dict.fromkeys(ws.KEEP, 500)
        self.assertEqual(ws.export_sizes(sizes), (1500, 1500))
        for filename, size in (("admission.json", 601), ("bench", 64 << 20)):
            with self.assertRaises(ValueError):
                ws.export_sizes(dict(sizes, **{filename: size}))


if __name__ == "__main__":
    unittest.main()
