# SPDX-License-Identifier: MIT
"""Synthetic parser fixtures; no GPU, model, ISA legality or speed evidence."""
import importlib.util
from pathlib import Path
import struct
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("hip_codeobjects", ROOT / "tools/qualification/hip_codeobjects.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(machine=224):
    data = bytearray(4160)
    data[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<H", data, 18, machine)
    struct.pack_into("<Q", data, 40, 4096)
    struct.pack_into("<HH", data, 58, 64, 1)
    return data


class ExtractionTest(unittest.TestCase):
    def test_padding_and_nested_magic(self):
        first, second = fixture(), fixture()
        first[128:134] = b"\x7fELF\x02\x01"
        for lead in (0, 1, 16, 128):
            for gap in (0, 7, 256):
                data = b"p" * lead + first + b"q" * gap + second
                self.assertEqual(module.codeobject_spans(data),
                                 [(lead, len(first)), (lead + len(first) + gap, len(second))])

    def test_non_gpu_elf(self):
        first, second = fixture(62), fixture()
        self.assertEqual(module.codeobject_spans(first + second), [(len(first), len(second))])

    def test_truncation(self):
        for data in (b"\x7fELF\x02", fixture()[:-1]):
            with self.assertRaises(ValueError):
                module.codeobject_spans(data)

    def test_bad_section_table(self):
        for offset, width, count in ((0, 64, 1), (4096, 32, 1), (4096, 64, 0), (4096, 64, 2)):
            data = fixture()
            struct.pack_into("<Q", data, 40, offset)
            struct.pack_into("<HH", data, 58, width, count)
            with self.assertRaises(ValueError):
                module.codeobject_spans(data)

    def test_sections_past_table_and_nobits(self):
        data = fixture() + bytearray(128)
        struct.pack_into("<IIQQQQIIQQ", data, 4096, 0, 1, 0, 0, 4160, 128, 0, 0, 1, 0)
        self.assertEqual(module.codeobject_spans(data), [(0, len(data))])
        struct.pack_into("<I", data, 4100, 8)
        self.assertEqual(module.codeobject_spans(data), [(0, 4160)])
        struct.pack_into("<I", data, 4100, 1)
        with self.assertRaises(ValueError):
            module.codeobject_spans(data[:-1])


if __name__ == "__main__":
    unittest.main()
