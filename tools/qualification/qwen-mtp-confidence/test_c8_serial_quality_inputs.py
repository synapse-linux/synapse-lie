# SPDX-License-Identifier: MIT
"""Fixture structure only. Physical IDs require the pinned Q2 header."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

from c8_serial_quality_inputs import BOUNDARY, LENGTH, extend, materialize
from gdn_pair.quality_cases import cases


class QualityInputs(unittest.TestCase):
    def test_stable_records_preserve_task(self):
        prefix = {}
        for turn in (0, 1):
            for name, messages in cases(turn):
                key = name.split("-")[0]
                original = json.dumps(messages)
                long, row = extend(key, messages,
                                   lambda m: list("".join(item["content"] for item in m).encode()))
                self.assertEqual(len(row), LENGTH)
                self.assertEqual(prefix.setdefault(key, row[:6144]), row[:6144])
                self.assertEqual(long[1:], messages[1:])
                self.assertEqual(long[0]["content"].split(BOUNDARY)[1], messages[0]["content"])
                self.assertEqual(json.dumps(messages), original)
        self.assertEqual(len({bytes(p) for p in prefix.values()}), 8)

    def test_flatten_by_user_without_overwriting(self):
        group = [dict(case=name, tokens=[i]*LENGTH) for i, (name, _) in enumerate(cases(0))]
        expected = materialize({"direct": group})
        with tempfile.TemporaryDirectory() as root:
            output = Path(root)/"new"
            self.assertEqual(materialize({"direct": group}, output), expected)
            raw = (output/"direct.json").read_bytes()
            self.assertEqual(sha256(raw).hexdigest(), expected["direct"]["sha256"])
            self.assertEqual(json.loads(raw)[::LENGTH], list(range(8)))
            with self.assertRaises(FileExistsError):
                materialize({"direct": group}, output)
            with self.assertRaisesRegex(ValueError, "cohort size"):
                materialize({"short": group[:-1]})
