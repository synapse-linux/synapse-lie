# SPDX-License-Identifier: MIT
import hashlib
import io
import unittest

from walk_capture import capture_walk


class WalkCaptureTest(unittest.TestCase):
    corpus = b"[12,34,567]"
    complete = b'{"event":"complete","exit_code":0}\n'
    prefix = b'{"event":"input","physical_ids":[12,34]}\n'

    def test_receipt_reconstructs_raw_bytes(self):
        raw = self.prefix + self.complete
        out = io.BytesIO()
        receipt = capture_walk(io.BytesIO(raw), out, self.corpus, 1)
        self.assertEqual(receipt["raw_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(out.getvalue().replace(b"@5@", b"12,34"), raw)

    def test_malformed_streams_fail(self):
        for raw in (self.prefix, self.complete, self.prefix + self.complete * 2,
                    self.prefix.replace(b"12,34", b"12,35") + self.complete,
                    self.prefix.replace(b"12,34", b"12,3") + self.complete):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                capture_walk(io.BytesIO(raw), io.BytesIO(), self.corpus, 1)
