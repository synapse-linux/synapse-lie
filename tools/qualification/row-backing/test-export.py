# SPDX-License-Identifier: MIT
"""Private-file export and refusal checks; no original model is accessed."""
import hashlib
import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('backing_export', Path(__file__).with_name('export.py'))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.private = tempfile.TemporaryDirectory(prefix='row-backing-private-', dir=Path.cwd())
        self.root = Path(self.private.name)
        self.source, self.target = self.root/'source', self.root/'target'
        self.payload = bytes((i*17+i//251) % 256 for i in range(524608))
        self.source.write_bytes(b'header'*171+self.payload+b'footer')
        self.offset = 1026
        fd = os.open(self.source, os.O_RDONLY)
        try:
            self.expected = module.identity(fd)
        finally:
            os.close(fd)

    def tearDown(self):
        self.private.cleanup()

    def run_export(self):
        return module.export(self.source, self.expected, self.offset, len(self.payload), self.target)

    def test_exact_range_and_policy(self):
        before = self.source.read_bytes()
        result = self.run_export()
        self.assertEqual(self.target.read_bytes(), self.payload)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(result['source_range_sha256'], hashlib.sha256(self.payload).hexdigest())
        self.assertEqual(result['byte_equality_verified'], len(self.payload))
        self.assertEqual(result['backing_stat']['bytes'], len(self.payload))
        self.assertTrue(result['unencoded_full_coverage'])
        self.assertEqual(self.target.stat().st_mode & 0o777, 0o400)

    def test_existing_target_is_untouched(self):
        self.target.write_bytes(b'retained')
        with self.assertRaises(FileExistsError): self.run_export()
        self.assertEqual(self.target.read_bytes(), b'retained')

    def test_wrong_source_identity(self):
        self.expected['inode'] += 1
        with self.assertRaises(AssertionError): self.run_export()
        self.assertFalse(self.target.exists())

    def test_short_range(self):
        self.offset += self.expected['bytes']
        with self.assertRaises(AssertionError): self.run_export()
        self.assertFalse(self.target.exists())

    def test_corrupted_copy_is_rejected(self):
        real = module.full_write
        def corrupt(fd, data, offset):
            real(fd, bytes([data[0]^1])+data[1:], offset)
        with patch.object(module, 'full_write', corrupt):
            with self.assertRaisesRegex(ValueError, 'byte mismatch'): self.run_export()

    def test_full_read_refuses_eof(self):
        fd = os.open(self.source, os.O_RDONLY)
        try:
            with self.assertRaises(EOFError): module.full_read(fd, 32, self.expected['bytes']-4)
        finally:
            os.close(fd)


if __name__ == '__main__':
    unittest.main()
