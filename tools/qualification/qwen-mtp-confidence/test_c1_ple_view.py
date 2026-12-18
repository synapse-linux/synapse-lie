# SPDX-License-Identifier: MIT
"""Counterexamples for the PLE mapping-only diagnostic."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from primary_hint import view
from primary_hint.review_view import audit


class MappingTest(unittest.TestCase):
    def setUp(self):
        ticks = [1, 2, 3, 41, 42, 43, 82]
        self.rows = [dict(tag=tag, start=t*10**9, end=t*10**9+100,
                          counters=[t]*8+[100-t,t,t]) for t,tag in zip(
            ticks, ('before', 'opened', 'held', 'held', 'closed', 'retired', 'retired'))]
        self.rows[1].update(device=12, inode=11, size=177280286720, links=0)
        self.stat = dict(device=12, inode=7)

    def test_audit(self):
        row = audit(self.rows, 'B', self.stat)
        self.assertEqual(row['total']['writes'], 81)
        self.assertEqual([row[key]['write_sectors'] for key in ('setup','held','retirement')],
                         [1,39,41])
        with self.assertRaises(ValueError):
            audit(self.rows, 'A', self.stat)
        self.rows[1]['size'] = 0
        self.assertEqual(audit(self.rows, 'A', self.stat)['samples'], 7)

    def test_bad_counter_or_scope(self):
        for index, change in [(1,dict(links=1)),(1,dict(inode=7)),(2,dict(tag='retired')),
                              (2,dict(counters=[0]*11)),(3,dict(start=6*10**9)),
                              (4,dict(start=2)),(6,dict(end=4))]:
            rows = deepcopy(self.rows)
            rows[index].update(change)
            with self.assertRaises(ValueError):
                audit(rows, 'B', self.stat)

    def test_small_view(self):
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            src = Path(tmp)/'input'
            src.write_bytes(b'a'*8192)
            stat = src.stat()
            with (patch.object(view, 'OFFSET', 4096), patch.object(view, 'LENGTH', 4096),
                  patch.object(view, 'observe', return_value=[]),
                  patch.object(view, 'DEVICE', Path(tmp)/'counters'),
                  patch.object(view.os, 'statvfs') as volume, src.open('rb') as f):
                volume.return_value.f_bavail = 10**12
                volume.return_value.f_frsize = 1
                view.DEVICE.write_text('0 '*11)
                for arm, expected in [('A', 0), ('B', 8192)]:
                    try:
                        rows = view.probe(f.fileno(), arm)
                    except OSError as exc:
                        if exc.errno in (25, 95):
                            self.skipTest('Filesystem lacks the required anonymous file or clone ioctl')
                        raise
                    self.assertEqual(rows[1]['size'], expected)
                    self.assertEqual(rows[1]['links'], 0)
                    self.assertEqual(rows[-1]['tag'], 'closed')
            self.assertEqual(src.read_bytes(), b'a'*8192)
            self.assertEqual(stat.st_mtime_ns, src.stat().st_mtime_ns)


if __name__ == '__main__':
    unittest.main()
