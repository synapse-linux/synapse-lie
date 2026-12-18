# SPDX-License-Identifier: MIT
"""Regression checks for the four-chunk, eight-user review boundary."""
import unittest
from unittest.mock import patch

import c8_multi_credit as multi


class FourChunkCredit(unittest.TestCase):
    def test_substitute_parser_rejected(self):
        for left, right in (("", ""), ("# other", ""), ("", "# other")):
            with self.assertRaisesRegex(ValueError, "base reviewers"):
                multi.reviewer(left, right)

    def test_markers_required_even_if_pins_update(self):
        import hashlib
        parser = "\nimport re\nORDER = ()\n"
        rules = "def verify_transition(lines): pass"
        with patch.object(multi, "FOUR", hashlib.sha256(parser.encode()).hexdigest()), \
                patch.object(multi, "ONE", hashlib.sha256(rules.encode()).hexdigest()), \
                self.assertRaisesRegex(ValueError, "unexpected structure"):
            multi.reviewer(parser, rules)
