# SPDX-License-Identifier: MIT
import unittest

from score_tasks import grade_ids


class Scores(unittest.TestCase):
    def grade(self, tokens, task="exact_recall"):
        vocab = ["VIOLET-42", "<|im_end|>", ".", '{"remaining":362}', '{"remaining":"362"}']
        result = dict(ids=tokens, finish="length")
        grade_ids(task, result, vocab, 1)
        return result

    def test_require_the_first_marker(self):
        self.assertFalse(self.grade([0])["passed"])
        self.assertFalse(self.grade([1, 0, 1])["passed"])
        self.assertFalse(self.grade([0, 2, 1])["passed"])
        result = self.grade([0, 1, 2, 1])
        self.assertTrue(result["passed"])
        self.assertEqual(result["first_im_end_index"], 1)
        self.assertEqual(result["ids"], [0, 1, 2, 1])
        self.assertEqual(result["finish"], "length")

    def test_math_type_and_vocabulary(self):
        self.assertTrue(self.grade([3, 1], "structured_math")["passed"])
        self.assertFalse(self.grade([4, 1], "structured_math")["passed"])
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            self.grade([0, 1, -1])
