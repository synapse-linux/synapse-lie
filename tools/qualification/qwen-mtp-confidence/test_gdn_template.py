# SPDX-License-Identifier: MIT
import tempfile
import unittest
from pathlib import Path

from gdn_template import encode, load_metadata


class TemplateTest(unittest.TestCase):
    def test_role_boundaries_and_newlines(self):
        lexicon = ["<|im_start|>", "u", "s", "e", "r", "Ċ", "ĊĊ", "<think>", "</think>", "Ġ"]
        ids = {w: i for i, w in enumerate(lexicon)}
        self.assertEqual(encode("<|im_start|>user\n<think>\n\n</think>\n\n", ids, {("Ċ", "Ċ"): 0}),
                         [0, 1, 2, 3, 4, 5, 7, 6, 8, 6])

    def test_rank_and_individual_digits(self):
        self.assertEqual(encode("aba 12", {"a": 0, "ba": 1, "Ġ": 2, "1": 3, "2": 4},
                                {("1", "2"): 0, ("b", "a"): 1, ("a", "b"): 2}), [0, 1, 2, 3, 4])

    def test_reject_out_of_scope_inputs(self):
        with self.assertRaisesRegex(ValueError, "ASCII"):
            encode("caffè", {}, {})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "prefix.bin"
            with path.open("wb") as file:
                file.truncate(12 << 20)
            with self.assertRaisesRegex(ValueError, "header drift"):
                load_metadata(path, dict(header_bytes=12 << 20, header_sha256="0"*64))
