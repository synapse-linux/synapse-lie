#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only checks for the off-clock, read-only host sampling protocol."""
from pathlib import Path
import tempfile
import unittest

from c1_model_order import select, timing_names
from c1_residency import sample_pages


class Order(unittest.TestCase):
    def test_equal_arms_and_two_orders_without_interleaving(self):
        names = list(timing_names())
        self.assertEqual(len(set(names)), 16)
        for group, label, order in ((names[:8], 'q4-ar', 'BAABABBA'),
                                    (names[8:], 'q2-mtp', 'ABBABAAB')):
            self.assertTrue(all(n.startswith('timing-'+label+'-') for n in group))
            self.assertEqual(''.join('B' if 'quad' in n else 'A' for n in group), order)
            self.assertEqual([n[-1] for n in group], list('aabbccdd'))

    def test_ordered_sampling(self):
        self.assertEqual(select({9, 0, 3, 5, 1, 2}, 3), [0, 2, 5])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name)/'fixture'
        self.file.write_bytes(bytes(16384))
        s = self.file.stat()
        self.asset = dict(path=str(self.file), stat=dict(device=s.st_dev, inode=s.st_ino,
                          bytes=s.st_size, mtime_ns=s.st_mtime_ns, ctime_ns=s.st_ctime_ns))
        self.view = dict(origin=4096, length=12288, groups=dict(prompt=[0, 2], decode=[1]))

    def test_private_view(self):
        result = sample_pages(self.asset, self.view)
        self.assertEqual(result['masks'], dict(prompt='11', decode='1'))
        self.assertEqual(result['read_bytes_delta'], 0)
        self.assertEqual(self.file.read_bytes(), bytes(16384))

    def test_wrong_range(self):
        for key, value in (('origin', 4097), ('origin', -4096), ('length', 16384)):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                sample_pages(self.asset, {**self.view, key: value})

    def test_invalid_page_indices(self):
        for entries in ([0, 3], [0, 0], [1, 0], [-1], [True], []):
            self.view['groups']['decode'] = entries
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                sample_pages(self.asset, self.view)

    def test_replaced_source(self):
        self.asset['stat']['inode'] += 1
        with self.assertRaisesRegex(ValueError, 'identity'):
            sample_pages(self.asset, self.view)


if __name__ == '__main__':
    unittest.main()
