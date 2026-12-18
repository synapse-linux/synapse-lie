# SPDX-License-Identifier: MIT
"""Counterexamples for the compact device section, no GPU or codec needed."""
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import c1_hc_quality as quality


class CompactDevice(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.original = self.root / "plain"
        self.compact = self.root / "packed"
        self.images = {}
        plain, packed, entries = bytearray(), bytearray(), []
        for i in range(47):
            tag = bytes([i])
            image = b"\x7fELF" + tag
            obj = quality.CLANG.ljust(4096, b"\0") + image
            self.images[tag] = obj
            record = quality.CCOB + struct.pack("<QQQ", 33, len(obj), 0) + tag
            entries.append(dict(before=len(obj), after=len(record), bundle=quality.digest(record),
                                image=quality.digest(image)))
            for data, block in ((plain, obj), (packed, record)):
                data.extend(bytes(-len(data) % 4096))
                data.extend(block)
        self.original.write_bytes(plain)
        self.compact.write_bytes(packed)
        self.proof = dict(sha256=quality.digest(packed), bytes=len(packed), before=len(plain),
                          original=quality.digest(plain), objects=entries)
        decoder = patch.object(quality, "unpack", side_effect=self.images.__getitem__)
        decoder.start()
        self.addCleanup(decoder.stop)

    def verify(self):
        return quality.compare_objects(self.original, self.compact, self.proof,
                                       expected_hip=self.proof["original"])

    def test_device_bytes_and_order(self):
        self.assertEqual(self.verify()["objects"], 47)
        self.proof["objects"].reverse()
        with self.assertRaisesRegex(ValueError, "CCOB record"):
            self.verify()

    def test_decoder_changes_device_bytes(self):
        self.images[b"\x00"] = self.images[b"\x01"]
        with self.assertRaisesRegex(ValueError, "image changed"):
            self.verify()

    def test_decoder_changes_bundle_header(self):
        obj = self.images[b"\x01"]
        self.images[b"\x01"] = obj[:80] + b"!" + obj[81:]
        with self.assertRaisesRegex(ValueError, "section mismatch"):
            self.verify()

    def test_missing_last_bundle_even_with_new_digest(self):
        data = self.compact.read_bytes()[:-33]
        self.compact.write_bytes(data)
        self.proof.update(bytes=len(data), sha256=quality.digest(data))
        with self.assertRaisesRegex(ValueError, "bundle count"):
            self.verify()
