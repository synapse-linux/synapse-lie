# SPDX-License-Identifier: MIT
"""Synthetic ELF/disassembly parser fixtures, not executable GPU code."""
import tempfile
import struct
import unittest
from pathlib import Path

from amdgpu_function_isa import count_function


def fixture(root, instructions=None):
    instructions = instructions or [('v_dual_add_f32', [0xCAFEBABE, 0x12345678]),
                                    ('s_endpgm', [0xBF810000])]
    padding = [('s_nop', [0xBF800000]), ('s_code_end', [0xBF9F0000])]
    body = b''.join(struct.pack('<I', w) for _, words in instructions for w in words)
    text = body + b''.join(struct.pack('<I', w) for _, words in padding for w in words)
    shoff = (64 + len(text) + 7) // 8 * 8
    symbols = shoff + 4 * 64
    strings = symbols + 48
    raw = bytearray(strings + 6)
    raw[:6] = b'\x7fELF\x02\x01'
    struct.pack_into('<H', raw, 18, 224)
    struct.pack_into('<Q', raw, 40, shoff)
    struct.pack_into('<HH', raw, 58, 64, 4)
    raw[64:64 + len(text)] = text
    struct.pack_into('<IIQQQQIIQQ', raw, shoff + 64, 0, 1, 6, 0x1000, 64, len(text), 0, 0, 4, 0)
    struct.pack_into('<IIQQQQIIQQ', raw, shoff + 128, 0, 2, 0, 0, symbols, 48, 3, 1, 8, 24)
    struct.pack_into('<IIQQQQIIQQ', raw, shoff + 192, 0, 3, 0, 0, strings, 6, 0, 0, 1, 0)
    struct.pack_into('<IBBHQQ', raw, symbols + 24, 1, 0x12, 0, 1, 0x1000, len(body))
    raw[strings:] = b'\0kern\0'
    path = root / 'synthetic.hsaco'
    path.write_bytes(raw)
    lines = ['0000000000001000 <kern>:']
    at = 0x1000
    for name, words in instructions + padding:
        lines.append(f'\t{name}  // {at:016X}: ' + ' '.join(f'{word:08X}' for word in words))
        at += 4 * len(words)
    return path, '\n'.join(lines) + '\n'


class Parser(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_padding_and_dual_packet(self):
        path, text = fixture(self.root)
        result = count_function(path, 'kern', text)
        self.assertEqual(result['instruction_packets'], 2)
        self.assertEqual(result['byte_size'], 12)
        self.assertEqual(result['excluded_padding'], {'s_nop': 1, 's_code_end': 1})
        self.assertTrue(result['full_function_byte_coverage'])

    def test_multiple_return_blocks(self):
        path, text = fixture(self.root, [('s_endpgm', [0xBF810000]),
                                        ('s_nop', [0xBF800000]),
                                        ('s_endpgm', [0xBF810000])])
        result = count_function(path, 'kern', text)
        self.assertEqual(result['instruction_packets'], 3)
        self.assertEqual(result['instructions']['s_endpgm'], 2)
        self.assertEqual(result['instructions']['s_nop'], 1)

    def test_branch_target_annotation(self):
        path, text = fixture(self.root, [('s_branch', [0xBF820000]),
                                        ('s_endpgm', [0xBF810000])])
        text = text.replace('BF820000\n', 'BF820000 <kern+0x4>\n')
        result = count_function(path, 'kern', text)
        self.assertEqual(result['instruction_packets'], 2)
        self.assertEqual(result['instructions']['s_branch'], 1)

    def test_reject_wrong_bytes_missing_and_repeated_rows(self):
        path, text = fixture(self.root)
        wrong = [text.replace('CAFEBABE', 'CAFEBABF'),
                 text.replace('0000000000001008', '0000000000001004'),
                 text.replace('0000000000001000 <kern>:', '0000000000001000 <other>:'),
                 text.replace('\ts_endpgm  // 0000000000001008: BF810000\n', ''),
                 text.replace('\ts_code_end', '\tv_add_f32'),
                 text.replace('\ts_endpgm  // 0000000000001008: BF810000\n',
                              '\ts_endpgm  // 0000000000001008: BF810000\n' * 2)]
        for variant in wrong:
            with self.subTest(text=variant), self.assertRaises(ValueError):
                count_function(path, 'kern', variant)

    def test_missing_symbol_and_invalid_elf(self):
        path, text = fixture(self.root)
        with self.assertRaises(ValueError):
            count_function(path, 'missing', text)
        path.write_bytes(b'not-an-ELF')
        with self.assertRaises(ValueError):
            count_function(path, 'kern', text)


if __name__ == '__main__':
    unittest.main()
