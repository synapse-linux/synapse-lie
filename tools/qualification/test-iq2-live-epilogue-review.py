#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reject bad private graph/count contracts; retain slow timing pairs."""
import copy
import importlib.util
from pathlib import Path
import unittest

spec=importlib.util.spec_from_file_location('review',Path(__file__).with_name('review-iq2-halfwave.py'))
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)


class Review(unittest.TestCase):
    def records(self,bn):
        binding=dict(tile_rows=bn,native_symbol='_Znative_exact',candidate_symbol='_Zcandidate_exact')
        if bn==64:
            counts=[[40]*512,[[0,1,15,33,49,57,57][e%7]for e in range(512)]]
        else:
            counts=[[80]*256+[0]*256,[65]*64+[97]*64+[113]*41+[475]+[0]*342]
        rows=[dict(binding='iq2-live-epilogue-graph-v1',tile_rows=bn,
            native=binding['native_symbol'],candidate=binding['candidate_symbol'],grid=[10,3,1],threads=256)]
        rows += [dict(distribution=6+i,tile_rows=bn,counts=c)for i,c in enumerate(counts)]
        return binding,rows

    def test_exact(self):
        for bn in (64,128):
            binding,rows=self.records(bn)
            self.assertTrue(review.live_epilogue_records(rows,binding)['graph_functions_and_grid_exact'])

    def test_faults(self):
        for bn in (64,128):
            binding,rows=self.records(bn)
            mutations=[lambda x:x.pop(0),lambda x:x.append(copy.deepcopy(x[0])),
                lambda x:x[0].update(native='_Zwrong'),lambda x:x[0].update(candidate='_Zwrong'),
                lambda x:x[0].update(grid=[10,4,1]),lambda x:x[0].update(threads=128),
                lambda x:x[0].update(tile_rows=32),lambda x:x[1]['counts'].__setitem__(0,0),
                lambda x:x[2]['counts'].__setitem__(1,1024),lambda x:x.pop(2),
                lambda x:x[0].update(native=binding['candidate_symbol'],candidate=binding['native_symbol'])]
            for mutation in mutations:
                bad=copy.deepcopy(rows);mutation(bad)
                with self.assertRaises(AssertionError):review.live_epilogue_records(bad,binding)

    def test_slow_pairs_not_discarded(self):
        rows=[]
        for pattern,base in [(6,7),(7,16)]:
            for sample in range(8):
                rows.append(dict(pattern=pattern,sample=sample,warmup=sample<2,
                    order='BA'if sample&1 else'AB',case=base+sample,repeats=64,
                    conditioning_calls=2,route='eager_stream_sync_wall_conditioned2',
                    native_ms=1.0,candidate_ms=4.0 if sample==7 else 0.9))
        checked=review.timing_check(rows)
        self.assertEqual(checked['6']['favorable_pairs'],5)
        self.assertGreater(checked['6']['candidate_ms'],checked['6']['native_ms'])
        self.assertEqual(len(checked['6']['samples']),8)


if __name__=='__main__':
    unittest.main()
