# SPDX-License-Identifier: MIT
"""Counterexamples for partial time samples and the mapping control."""
from copy import deepcopy
import unittest

from c1_ple_storage import contrast, inside, write_crossings
from primary_hint.timeline import PART


def sample(start, end):
    return dict(start_ns=start, end_ns=end,
                process=dict(read_bytes=start*512),
                block={PART:dict(read_ios=start,read_sectors=start,read_ms=start*2,
                                 write_ios=start,write_sectors=start*8,inflight=100-start)})


class ConsumerTest(unittest.TestCase):
    def setUp(self):
        self.samples = [sample(a,b) for a,b in [(1,4),(5,11),(12,13),(15,16),(18,21),(25,27)]]

    def test_straddling_samples_are_excluded(self):
        row = inside(self.samples,10,20)
        self.assertEqual(row['samples'],2)
        self.assertEqual(row['read_ios'],3)
        self.assertEqual(row['process_bytes'],3*512)
        self.assertEqual(row['peak'],88)
        self.assertEqual(row['write_sectors'],3*8)
        self.assertEqual(row['outer_write_sectors'],24*8)
        self.assertEqual(row['inner_start_ns'],3)
        self.assertEqual(row['inner_end_ns'],5)
        self.assertEqual(row['outer_lead_ns'],9)
        self.assertEqual(row['outer_lag_ns'],7)
        self.assertEqual(inside(self.samples,12,16)['samples'],2)

    def test_missing_and_inverted_intervals(self):
        for rows in (self.samples[1:], self.samples[:-1], self.samples[:2]+self.samples[3:],
                     self.samples[::-1],self.samples+self.samples):
            with self.assertRaises(ValueError):
                inside(rows,10,20)

    def test_bad_counter(self):
        for name in ('write_sectors','read_ios','read_bytes'):
            rows = deepcopy(self.samples)
            (rows[3]['process'] if name=='read_bytes' else rows[3]['block'][PART])[name] = 0
            with self.assertRaises(ValueError):
                inside(rows,10,20)

    def test_order_and_both_windows(self):
        threshold = 128*2048
        rows = {f'mapping-{i}-{arm}':dict(setup=dict(write_sectors=100),
                held=dict(write_sectors=x),retirement=dict(write_sectors=x))
                for i,(arm,x) in enumerate(zip('ABBA',[0,threshold,threshold+3,3]))}
        self.assertTrue(contrast(rows)['reproduced'])
        for key in ('mapping-1-B','mapping-2-B'):
            for stage in ('setup','held','retirement'):
                changed = deepcopy(rows)
                changed[key][stage]['write_sectors'] -= 1
                self.assertFalse(contrast(changed)['reproduced'])

    def test_write_crossings_inside_lifetime_only(self):
        rows = [dict(tag=tag, start=i*100, end=i*100+10, counters=[value]*11)
                for i, (tag, value) in enumerate(zip(
                    ('before', 'opened', 'held', 'held', 'held', 'closed', 'retired'),
                    (0, 40, 50, 129, 140, 400, 500)))]
        self.assertEqual(write_crossings(rows), [[0, 110], [190, 310]])
        for r in rows[2:5]:
            r['counters'][6] = 40
        self.assertEqual(write_crossings(rows), [])


if __name__ == '__main__':
    unittest.main()
