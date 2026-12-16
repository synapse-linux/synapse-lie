# SPDX-License-Identifier: MIT
"""Counterexamples for prefix reconstruction. No remote files or GPU required."""
from hashlib import sha256
import unittest

from c1_factored_walk import restore


class FactoredWalk(unittest.TestCase):
    def setUp(self):
        self.corpus = b"[123,45,6]"
        line = b'{"event":"input","physical_ids":[123,45],"other":1}\r\n'
        self.digest = sha256(line * 128).hexdigest()
        self.factored = line.replace(b"123,45", b"@6@") * 128

    def test_hash_original_stream_without_duplicating_arrays(self):
        rows = restore(self.factored, self.corpus, self.digest)
        self.assertEqual(rows, [dict(event="input", physical_ids=[], other=1)] * 128)

    def test_short_prefix_ending_inside_id(self):
        with self.assertRaisesRegex(ValueError, "prefix length"):
            restore(self.factored.replace(b"@6@", b"@5@", 1), self.corpus, self.digest)

    def test_changed_input_or_line_ending(self):
        for raw, corpus in ((self.factored, b"[123,46,6]"),
                            (self.factored.replace(b"\r\n", b"\n", 1), self.corpus)):
            with self.assertRaisesRegex(ValueError, "raw stream mismatch"):
                restore(raw, corpus, self.digest)

    def test_missing_placeholder(self):
        with self.assertRaisesRegex(ValueError, "missing or misplaced"):
            restore(self.factored.replace(b"@6@", b"123,45", 1), self.corpus, self.digest)
