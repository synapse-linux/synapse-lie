# SPDX-License-Identifier: MIT
"""Full retained mark ABI and protected descriptor mutation controls."""
import importlib.util
import json
from pathlib import Path
import re
import sys
import unittest

Q = Path(__file__).resolve().parent
sys.path.insert(0, str(Q))
spec = importlib.util.spec_from_file_location('word_audit', Q/'indexer-word-audit.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture():
    return json.loads((Q/'indexer_word/native-ABI-fixture.json').read_bytes())


def notes(block, symbol):
    return m.read_kernel_notes('amdhsa.kernels:\n  - .args:\n'+block+
        '\namdhsa.target: amdgcn-amd-amdhsa--gfx1151\n', symbol)


class Audit(unittest.TestCase):
    def test_register_allocation_only_permitted_for_candidate(self):
        native = fixture()['native_notes']
        block = native['complete_selected_block'].replace(m.NATIVE, m.SYMBOLS['candidate'])
        changed = notes(block, m.SYMBOLS['candidate'])
        m.validate_metadata(native, changed, sentinel=True)
        block, n = re.subn(r'(?m)^(    \.vgpr_count:)[^\n]+$', r'\1 46', block)
        self.assertEqual(n, 1)
        changed = notes(block, m.SYMBOLS['candidate'])
        m.validate_metadata(native, changed, sentinel=False)
        with self.assertRaises(ValueError):
            m.validate_metadata(native, changed, sentinel=True)

    def test_every_argument_attribute_and_other_metadata_field_is_preserved(self):
        native = fixture()['native_notes']
        block = native['complete_selected_block'].replace(m.NATIVE, m.SYMBOLS['candidate'])
        lines = block.splitlines()
        checks = 0
        for i, line in enumerate(lines):
            match = re.fullmatch(r'(\s*(?:-\s*)?\.[\w_]+:)\s*(.+)', line)
            version_item = False
            if not match:
                match = re.fullmatch(r'(\s*-\s*)([0-9]+)', line)
                if not match:
                    continue
                version_item = True
            key = 'language-version-item' if version_item else match[1].lstrip().removeprefix('- ').strip()[:-1]
            if key in ('.name', '.symbol', '.vgpr_count', '.sgpr_count', '.language_version'):
                continue
            value = match[2]
            wrong = str(int(value)+1) if value.isdecimal() else 'invalid'
            changed = list(lines)
            changed[i] = match[1]+' '+wrong
            with self.subTest(line=i, key=key), self.assertRaises(ValueError):
                m.validate_metadata(native, notes('\n'.join(changed), m.SYMBOLS['candidate']), sentinel=False)
            checks += 1
        # 21 explicit/implicit arguments: 63 offset/size/kind fields plus
        # 3 address spaces; 12 other kernel attributes and 2 version items.
        self.assertEqual(checks, 80)

    def test_every_protected_descriptor_bit_and_extent(self):
        raw = bytes.fromhex(fixture()['native_descriptor_hex'])
        self.assertEqual(len(raw), 64)
        for sentinel, expected in ((True, 448), (False, 432)):
            allowed = set(range(16*8, 24*8))
            if not sentinel:
                allowed |= set(range(48*8, 48*8+10))
                allowed |= set(range(44*8+4, 44*8+10))
            rejected = 0
            for bit in range(512):
                bad = bytearray(raw)
                bad[bit//8] ^= 1 << (bit%8)
                if bit in allowed:
                    m.descriptor_controls(raw, bytes(bad), sentinel=sentinel)
                else:
                    with self.subTest(sentinel=sentinel, bit=bit), self.assertRaises(ValueError):
                        m.descriptor_controls(raw, bytes(bad), sentinel=sentinel)
                    rejected += 1
            self.assertEqual(rejected, expected)
            for bad in (raw[:-1], raw+b'\0'):
                with self.assertRaises(ValueError):
                    m.descriptor_controls(raw, bad, sentinel=sentinel)


if __name__ == '__main__':
    unittest.main()
