# SPDX-License-Identifier: MIT
"""Adversarial symbolization controls: a nearby name is not a bounded symbol."""
import hashlib
import struct
import unittest

from kernel_symbol_ranges import Ranges, build_id, qualify, resolve


def note(desc=b'qualified kernel'):
    return struct.pack('<III', 4, len(desc), 3) + b'GNU\0' + desc + b'\0' * (-len(desc) % 4)


def fixture():
    metadata = dict(schema='synapse-lie.kernel-symbol-metadata.v1', boot_id='boot',
        elf_btf_sha256='btf', runtime_btf_sha256='btf',
        elf_notes_hex=note().hex(), runtime_notes_hex=note().hex(),
        sections=[dict(index=1, address=0x1000, size=0x1000, flags=6)],
        symbols=[['first', 0x1000, 32, 'STT_FUNC', 1],
                 ['first_alias', 0x1000, 32, 'STT_FUNC', 1],
                 ['label', 0x1010, 0, 'STT_NOTYPE', 1],
                 ['second', 0x1100, 32, 'STT_FUNC', 1],
                 ['second.cold', 0x1180, 16, 'STT_NOTYPE', 1]],
        mcount_locations=[0x1004, 0x1100])
    # The entry sites differ by ENDBR's four bytes. Both must give the same slide.
    text = '0000000000201004 first\n0000000000201100 second\n0000000000900000 mod [test]\n'
    tracing = dict(boot_id='boot', BTF_sha256='btf', text=text,
                   sha256=hashlib.sha256(text.encode()).hexdigest())
    return metadata, tracing


class Symbols(unittest.TestCase):
    def qualified(self, metadata=None, tracing=None):
        a, b = fixture()
        return qualify(a if metadata is None else metadata,
                       b if tracing is None else tracing, 'boot', 'btf', 2)

    def test_exact_slide_and_aliases(self):
        ranges, slide, proof = self.qualified()
        self.assertEqual(slide, 0x200000)
        self.assertEqual(proof['all_kernel_mcount_witnesses'], 2)
        self.assertEqual(proof['module_witnesses_not_used'], 1)
        self.assertEqual(resolve(ranges, slide, 0x201015)['aliases'], ['first', 'first_alias'])

    def test_size_bearing_cold_notype_is_resolved(self):
        ranges, slide, _ = self.qualified()
        self.assertEqual(resolve(ranges, slide, 0x20118f)['aliases'], ['second.cold'])

    def test_boundary_and_gap_never_inherit_nearest_name(self):
        ranges, slide, _ = self.qualified()
        self.assertTrue(resolve(ranges, slide, 0x20101f)['resolved'])
        for pc in (0x201020, 0x201050, 0x201190, 0x900000):
            self.assertFalse(resolve(ranges, slide, pc)['resolved'])

    def test_zero_size_labels_do_not_truncate_parent(self):
        ranges, slide, _ = self.qualified()
        self.assertEqual(resolve(ranges, slide, 0x20101f)['size'], 32)

    def test_overlapping_non_alias_ranges_are_ambiguous(self):
        m, t = fixture()
        m['symbols'].append(['overlap', 0x1008, 32, 'STT_FUNC', 1])
        ranges, slide, _ = self.qualified(m, t)
        self.assertEqual(resolve(ranges, slide, 0x201010)['reason'], 'overlapping ranges')

    def test_wrong_boot_or_btf_is_rejected(self):
        for obj, key in ((0, 'boot_id'), (1, 'boot_id'), (0, 'elf_btf_sha256'),
                         (0, 'runtime_btf_sha256'), (1, 'BTF_sha256')):
            with self.subTest(obj=obj, key=key), self.assertRaises(ValueError):
                pair = fixture(); pair[obj][key] = 'wrong'; self.qualified(*pair)

    def test_wrong_build_id_is_rejected(self):
        m, t = fixture(); m['runtime_notes_hex'] = note(b'other kernel').hex()
        with self.assertRaisesRegex(ValueError, 'build ID'): self.qualified(m, t)

    def test_truncated_empty_duplicate_notes(self):
        for data in (b'', note()[:-1], note()[:8], note() + note(), note(b'')):
            with self.subTest(data=data.hex()), self.assertRaises(ValueError): build_id(data)

    def test_non_gnu_note_cannot_supply_identity(self):
        data = bytearray(note()); data[12:16] = b'ABCD'
        with self.assertRaises(ValueError): build_id(bytes(data))

    def test_ftrace_tampering_is_rejected(self):
        m, t = fixture(); t['text'] += '\n'
        with self.assertRaisesRegex(ValueError, 'hash'): self.qualified(m, t)

    def test_inconsistent_relocation_is_rejected(self):
        m, t = fixture(); t['text'] = t['text'].replace('00201100', '00201104')
        t['sha256'] = hashlib.sha256(t['text'].encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'relocation'): self.qualified(m, t)

    def test_missing_duplicate_or_unmatched_mcount(self):
        for sites in ([], [0x1004, 0x1004], [0x1000, 0x1100], [0x1004]):
            m, t = fixture(); m['mcount_locations'] = sites
            with self.subTest(sites=sites), self.assertRaises(ValueError): self.qualified(m, t)

    def test_ambiguous_duplicate_names_still_need_exact_mcount(self):
        m, t = fixture()
        m['symbols'].append(['same', 0x1200, 32, 'STT_FUNC', 1])
        m['symbols'].append(['same', 0x1300, 32, 'STT_FUNC', 1])
        m['mcount_locations'] += [0x1204, 0x1300]
        t['text'] += '0000000000201204 same\n0000000000201300 same\n'
        t['sha256'] = hashlib.sha256(t['text'].encode()).hexdigest()
        self.assertEqual(self.qualified(m, t)[2]['all_kernel_mcount_witnesses'], 4)
        t['text'] = t['text'].replace('00201300', '00201304')
        t['sha256'] = hashlib.sha256(t['text'].encode()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'relocation mismatch'): self.qualified(m, t)

    def test_invalid_section_or_symbol_is_rejected(self):
        m, _ = fixture()
        cases = [([], m['sections']), (m['symbols'], m['sections'] + m['sections']),
                 (m['symbols'], [dict(index=1, address=0x1000, size=0x1000, flags=2)]),
                 ([['bad', 0x1000, 0x1001, 'STT_FUNC', 1]], m['sections']),
                 ([['bad', 0x1000, -1, 'STT_FUNC', 1]], m['sections'])]
        for symbols, sections in cases:
            with self.subTest(symbols=symbols), self.assertRaises(ValueError): Ranges(symbols, sections)

    def test_insufficient_or_duplicate_witnesses(self):
        for mode in ('only_module', 'duplicate', 'malformed'):
            m, t = fixture()
            if mode == 'only_module': t['text'] = '0000000000900000 mod [test]\n'
            elif mode == 'duplicate': t['text'] += '0000000000201004 first\n'
            else: t['text'] += 'not-an-address name extra fields\n'
            t['sha256'] = hashlib.sha256(t['text'].encode()).hexdigest()
            with self.subTest(mode=mode), self.assertRaises(ValueError): self.qualified(m, t)

    def test_invalid_counter_is_rejected(self):
        ranges, slide, _ = self.qualified()
        for pc in (-1, 2**64, True, 1.0):
            with self.subTest(pc=pc), self.assertRaises(ValueError): resolve(ranges, slide, pc)


if __name__ == '__main__':
    unittest.main()
