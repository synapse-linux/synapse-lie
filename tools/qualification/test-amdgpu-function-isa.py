# SPDX-License-Identifier: MIT
"""Synthetic ELF/disassembly parser fixtures, not executable GPU code."""
import tempfile
import struct
import unittest
from pathlib import Path

from amdgpu_function_isa import count_function, kernel_descriptor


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


def descriptor_fixture(root, descriptor_address=0x2000):
    path, text = fixture(root)
    old = path.read_bytes()
    shoff = struct.unpack_from('<Q', old, 40)[0]
    # Existing null/text plus separate allocated descriptor, symtab and strings.
    sections = [old[shoff + i * 64:shoff + (i + 1) * 64] for i in range(2)]
    symbols = shoff + 5 * 64
    strings = symbols + 3 * 24
    descriptor = (strings + 14 + 63) // 64 * 64
    raw = bytearray(descriptor + 64)
    raw[:shoff] = old[:shoff]
    struct.pack_into('<HH', raw, 58, 64, 5)
    raw[shoff:shoff + 128] = b''.join(sections)
    struct.pack_into('<IIQQQQIIQQ', raw, shoff + 128,
                     0, 1, 2, descriptor_address, descriptor, 64, 0, 0, 64, 0)
    struct.pack_into('<IIQQQQIIQQ', raw, shoff + 192,
                     0, 2, 0, 0, symbols, 72, 4, 1, 8, 24)
    struct.pack_into('<IIQQQQIIQQ', raw, shoff + 256,
                     0, 3, 0, 0, strings, 14, 0, 0, 1, 0)
    struct.pack_into('<IBBHQQ', raw, symbols + 24, 1, 0x12, 0, 1, 0x1000, 12)
    struct.pack_into('<IBBHQQ', raw, symbols + 48, 6, 0x11, 0, 2, descriptor_address, 64)
    raw[strings:strings + 14] = b'\0kern\0kern.kd\0'
    struct.pack_into('<q', raw, descriptor + 16, 0x1000 - descriptor_address)
    path.write_bytes(raw)
    return path, text, symbols, descriptor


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

    def test_descriptor_relative_entry_both_signs(self):
        for at in [0x2000, 0x800]:
            path, _, _, _ = descriptor_fixture(self.root, at)
            address, raw = kernel_descriptor(path, 'kern')
            self.assertEqual(address, at)
            self.assertEqual(len(raw), 64)
            self.assertEqual(address + struct.unpack_from('<q', raw, 16)[0], 0x1000)

    def test_descriptor_rejects_wrong_type_size_bounds_alignment_and_entry(self):
        path, _, symbols, descriptor = descriptor_fixture(self.root)
        original = path.read_bytes()
        shoff = struct.unpack_from('<Q', original, 40)[0]
        cases = [
            (symbols + 48 + 4, '<B', 0x12),
            (symbols + 48 + 16, '<Q', 63),
            (symbols + 48 + 8, '<Q', 0x2040),
            (symbols + 48 + 8, '<Q', 0x2001),
            (symbols + 48 + 0, '<I', 99),
            (symbols + 24 + 8, '<Q', 0x1001),
            (descriptor + 16, '<q', 0x1000 - 0x2000 + 256),
            (shoff + 128 + 8, '<Q', 0),
            (shoff + 128 + 4, '<I', 8),
        ]
        for offset, fmt, value in cases:
            raw = bytearray(original)
            struct.pack_into(fmt, raw, offset, value)
            path.write_bytes(raw)
            with self.subTest(offset=offset, value=value), self.assertRaises(ValueError):
                kernel_descriptor(path, 'kern')


if __name__ == '__main__':
    unittest.main()
