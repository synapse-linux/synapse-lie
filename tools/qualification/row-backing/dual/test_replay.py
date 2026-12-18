# SPDX-License-Identifier: MIT
import unittest
from replay import inspect_waits
from review import decisions


def sample(position, eligible=True, select=False):
    # The first eligible read finishes while another worker still runs.
    return [
        f'G01_WALK [{position},16,2,0,10,110,110,50,120,2,0,0]',
        f'G01_DUAL [{position},0,40,58,{int(eligible)},0,{int(select)}]',
        f'G01_DUAL [{position},1,44,55,0,0,0]',
        f'G01_READ [{position},0,320,0,0,1,39,60,30,91,2,0,0,0]',
        f'G01_READ [{position},1,640,0,0,1,43,82,20,103,1,208,0,0]',
    ]


def cases(**kwargs):
    return [s for i in range(4) for j in range(128) for s in sample(129*i+2+j,**kwargs)]


class Replay(unittest.TestCase):
    def test_overlap(self):
        for p in inspect_waits(cases()):
            self.assertEqual(p['probe_union'],128*8)
            self.assertEqual(p['read_union'],128*42)
            self.assertEqual(p['eligible_exclusive_union'],128*22)
            self.assertEqual(p['source_missing_union'],p['read_union'])
            self.assertEqual(p['both_missing'],128)
            self.assertEqual(p['both_missing_blocks'],128*208)
            self.assertEqual(p['both_missing_union'],128*20)

    def test_switch_counts_the_selected_source(self):
        for p in inspect_waits(cases(select=True)):
            self.assertEqual(p['switched'],128)
            self.assertEqual(p['source_missing_union'],128*20)

    def test_bad_switch(self):
        with self.assertRaisesRegex(ValueError,'unexpected routing'):
            inspect_waits(cases(eligible=False,select=True))

    def test_primary_became_resident(self):
        lines = ['G01_DUAL_MODE select']+sample(2)
        lines[2] = 'G01_DUAL [2,0,40,58,1,1,0]'
        tickets = {2:dict(start=50,end=120,exposed=60,physical=42,jobs=2)}
        item = decisions(lines,'select',tickets)[2]
        self.assertEqual((item['returned'],item['eligible'],item['switched']),(1,0,0))
        lines[2] = 'G01_DUAL [2,0,40,58,1,1,1]'
        with self.assertRaisesRegex(ValueError,'wrong row source'):
            decisions(lines,'select',tickets)

    def test_reject_out_of_order_sample(self):
        lines = ['G01_DUAL_MODE probe']+sample(2)
        lines[2] = 'G01_DUAL [2,0,40,61,1,0,0]'
        with self.assertRaisesRegex(ValueError,'probe span'):
            decisions(lines,'probe',{2:{}})

    def test_no_join_without_worker(self):
        lines = cases()
        with self.assertRaisesRegex(ValueError,'ticket coverage'):
            inspect_waits(lines[:-1])


if __name__ == '__main__':
    unittest.main()
