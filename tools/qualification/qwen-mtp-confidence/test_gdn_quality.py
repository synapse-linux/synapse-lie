# SPDX-License-Identifier: MIT
import json
import unittest

from gdn_pair.quality_cases import cases
from gdn_quality import check_policy, compare, compare_answers, dispatch, oracle, score
from gdn_quality_report import prefix_agreement


class QualityTest(unittest.TestCase):
    def test_equal_totals_cannot_hide_a_lost_task(self):
        a = dict(grades=dict(a="pass", b="value", c="value"), input_digest="ab", text_digest="x",
                 per_case=dict(a="1", b="2", c="3"))
        b = dict(a, grades=dict(a="value", b="pass", c="value"), text_digest="y",
                 per_case=dict(a="2", b="1", c="3"))
        self.assertEqual(compare_answers(a, b), dict(changed_ids=["a", "b"], lost=["a"],
                         recovered=["b"], text_equal=False, shared_errors=["c"]))
        for bad in (dict(b, input_digest="cd"), dict(b, per_case=dict(a="2", b="1"))):
            with self.assertRaises(AssertionError):
                compare_answers(a, bad)

    def test_legacy_default_is_not_an_explicit_policy(self):
        explicit = ["--scheduler", "fair"]
        check_policy([], "dec5-default", "dec5-default", [{}, {}])
        check_policy(explicit, "fair", "fair", [{"policy": "fair"}]*2)
        for argv, reported, expected in (([], "fair", "fair"), (explicit, "dec5-default", "dec5-default"),
                                         (explicit, "cold-exclusive", "cold-exclusive"),
                                         (explicit, "fair", "cold-exclusive"),
                                         (explicit * 2, "fair", "fair")):
            with self.assertRaises(AssertionError):
                check_policy(argv, reported, expected, [{"policy": expected}]*2)

    def test_scheduler_telemetry_must_match_each_turn(self):
        for expected, later in (("fair", {}), ("fair", {"policy": "cold-exclusive"}),
                                ("dec5-default", {"policy": "fair"})):
            legacy = expected == "dec5-default"
            argv = [] if legacy else ["--scheduler", expected]
            with self.assertRaises(AssertionError):
                check_policy(argv, expected, expected, [{} if legacy else {"policy": expected}, later])

    def test_only_aborts_allow_a_partial_prefix(self):
        fixed = {"case": ([31, 32], [4, 5], 1, 6)}
        def replay(ids, finish=5, terminal=None):
            return prefix_agreement({"case": ([31, 32], ids, finish, terminal)}, fixed)
        self.assertEqual(replay([4]), [])
        self.assertEqual(replay([4], 1, 6), ["case"])
        self.assertEqual(replay([4, 5], 1, 7), ["case"])
        self.assertEqual(replay([4, 6]), ["case"])
        self.assertEqual(replay([4, 5], 1, 6), [])
        with self.assertRaises(ValueError):
            prefix_agreement({"case": ([31], [4], 5, None)}, fixed)

    def test_only_complete_and_eligible_dispatches(self):
        begin = "LIE_QWEN_GDN_PAIR sessions=8 positions=16"
        end = "LIE_QWEN_MTP_BATCH_WITNESS sessions=8 target_rows=16"
        self.assertEqual(dispatch([begin, end, end], True), (2, 1))
        self.assertEqual(dispatch([end], False), (1, 0))
        for bad in ([begin], [end], [begin, begin, end], [begin, end.replace("16", "15")],
                    [begin, end.replace("MTP", "AR")]):
            with self.assertRaises(AssertionError):
                dispatch(bad, True)
        with self.assertRaises(AssertionError):
            dispatch([begin, end], False)

    def test_scoring_is_strict(self):
        self.assertEqual(score(" [1, 2] \n", [1, 2]), "pass")
        for text in ("[true,2]", "[1.0,2]", "[1]", "[2,1]", '["1",2]'):
            self.assertEqual(score(text, [1, 2]), "value")
        for text in ("1", "[] late", "`[1,2]`", "null", "[1,"):
            self.assertEqual(score(text, [1, 2]), "format")

    def test_answer_key(self):
        answers = oracle()
        self.assertEqual(set(answers), {k for turn in (0, 1) for k, _ in cases(turn)})
        self.assertEqual(len(answers), 16)
        direct = [
            [-9,-4,-4,0,3,5,6,8,10,12,17,17],
            "AB EF GH KL MN QR ST WX YZ".split(),
            "red blue gold white plum jade gray tan navy pink".split(),
            "teal red gray blue teal plum blue red gray plum".split(),
            [2,6,5,12,7,10,11,9,12,16],
            [0,3,8,15,24,35,48,63,80,99,120],
            "a.py lib.h log.csv foo.c TEST.md file.txt p.sh".split(),
            "Dan Bev Fin Gus Eve Ana Hal Cal".split(),
        ]
        corrected = [
            [17,12,10,8,6,5,3,0,-2,-4,-4,-9],
            "AB CD EF KL MN ST UV WX YZ".split(),
            "red white blue plum gold gray jade navy pink tan".split(),
            "gold red gray pink gold plum pink red gray plum".split(),
            [12,16,15,22,17,20,21,19,22,26],
            [2,5,10,17,26,37,50,65,82,101,122],
            "a.py lib.h net.ini foo.c TEST.md run.rs p.sh".split(),
            "Bev Fin Hal Gus Eve Ana Dan Cal".split(),
        ]
        for turn, key in enumerate((direct, corrected)):
            for (name, msgs), target in zip(cases(turn), key, strict=True):
                self.assertEqual(len(msgs), 2*turn+1)
                self.assertEqual(score(json.dumps(target), answers[name]), "pass", name)

    def test_existing_error_and_new_loss_are_separate(self):
        rows = {"quality-"+model+"-"+arm: dict(wide=1, input_digest="in", text_digest="out",
                grades={"x":"pass","y":"value"}, per_case={"x":"1","y":"2"})
                for model in ("q2","q4") for arm in ("ar","mtp","pair")}
        rows["quality-q2-pair"]["grades"]["x"] = "value"
        rows["quality-q2-pair"]["per_case"]["x"] = "3"
        self.assertEqual(compare(rows)["q2"]["new_failures"], ["x"])
        self.assertEqual(compare(rows)["q2"]["mtp_to_pair"], ["x"])
        self.assertEqual(compare(rows)["q4"]["new_failures"], [])
        rows["quality-q2-ar"]["input_digest"] = "different"
        with self.assertRaises(AssertionError):
            compare(rows)
