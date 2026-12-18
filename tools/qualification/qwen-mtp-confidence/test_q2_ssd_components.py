# SPDX-License-Identifier: MIT
"""Small wire fixtures only. No model or filesystem data required."""
import hashlib
import struct
import unittest

from q2_ssd_components import checkpoint, compare_sections


def fixture(context=4096, logit=0.25, hidden=0.5, gap=0, graph=None):
    if graph is None:
        graph = context
    header = struct.pack('<13I', 0x34565344, 2, context, 2048, graph, graph, 8, 1, 2, 1, 1, 1, 0x51573802)
    payload = header + struct.pack('<if', 13, logit)
    aux = b'aux!' + struct.pack('<f', hidden)
    h, f = bytearray(52), bytearray(192)
    h[:5], h[20] = b'KVC\1\2', 2
    struct.pack_into('<III', h, 8, 1, 0, context)
    struct.pack_into('<QI', h, 40, len(payload), 1)
    f[:8] = b'LIEKVC1\0'
    struct.pack_into('<6I', f, 8, 2, 192, 0x51573802, 2048, 5, 2)
    struct.pack_into('<I', f, 96, graph)
    struct.pack_into('<QQ', f, 128, 3, len(payload))
    struct.pack_into('<QI', f, 176, len(aux), 2)
    def row(role, dtype, n, byte_count, offset):
        return struct.pack('<4I6Q', role, 0, dtype, 1, n, 0, 0, 0, byte_count, offset)
    body = (b'x' + payload + b'ext' + aux + row(11, 1, 52, 52, 0) +
            row(1, 2, 1, 4, 52) + row(2, 4, 1, 4, 56+gap) +
            row(13, 1, 4, 4, 60) + row(65539, 4, 1, 4, 64))
    f[64:96] = hashlib.sha256(h + body + f).digest()
    return h + body + f


class ComponentTest(unittest.TestCase):
    def test_capacity_hits_and_last_used_are_independent_of_tensor_content(self):
        a = checkpoint(fixture())
        b = fixture(context=16384)
        b[12], b[32] = 4, 5
        result = checkpoint(b)
        self.assertNotEqual(a['checksum'], result['checksum'])
        self.assertEqual(a['sections'], result['sections'])
        self.assertEqual(result['sections']['65539/0'], hashlib.sha256(struct.pack('<f', 0.5)).hexdigest())

    def test_independent_auxiliary_and_trunk_changes(self):
        a = {'user': checkpoint(fixture())}
        for change, section in ((dict(logit=0.0), '2/0'), (dict(hidden=0.0), '65539/0')):
            b = {'user': checkpoint(fixture(**change))}
            self.assertEqual(compare_sections(a, b)['component_counts'], {section: 1})

    def test_invalid_framing_fails_even_with_a_refresh_of_the_checksum(self):
        for raw in (fixture(graph=1024), fixture(gap=1), fixture()[:-1]):
            with self.assertRaises(ValueError):
                checkpoint(raw)
        raw = fixture()
        raw[109] ^= 1
        with self.assertRaisesRegex(ValueError, 'digest'):
            checkpoint(raw)
