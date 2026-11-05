# SPDX-License-Identifier: MIT
"""Prove CU-mode reader retains original array gate and actual block64 geometry."""
import copy
import importlib.util
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
def load(name,file):
    spec=importlib.util.spec_from_file_location(name,HERE/file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
reader=load('cu_reader','review-q8-cu-mode.py')
toy=load('cu_reader_inputs','test-q8-k-row-pairs-review.py')

class Checks(unittest.TestCase):
    def test_actual_same_geometry(self):
        rows,symbols=toy.graph_records()
        for row in rows:
            if 'graph_node' in row and row['arm']==1:row['grid'][0]*=2
        result=reader.source.original.graph_contract(rows,symbols,64,1)
        self.assertEqual(result['candidate_rows_per_CTA'],1)
        self.assertEqual(result['explicit_pointer_arguments'],42)
        for field,value in [('block',[32,1,1]),('grid',[8192,1,1]),
                            ('arguments',[1,2,3]),('dynamic_lds',4),('symbol','wrong')]:
            bad=copy.deepcopy(rows)
            next(x for x in bad if 'graph_node' in x and x['arm']==1)[field]=value
            with self.assertRaises(AssertionError):reader.source.original.graph_contract(bad,symbols,64,1)
    def test_conditioning(self):
        rows=[dict((k if k!='paired_ms' else 'candidate_ms',v) for k,v in r.items()) | dict(conditioning_replays=8) for r in toy.timing_records()]
        values=reader.source.original.timing(rows,conditioned=True)
        self.assertEqual(values['16384']['measured_pairs'],12)
        with self.assertRaises(AssertionError):reader.source.original.timing(toy.timing_records(),conditioned=True)

if __name__=='__main__':unittest.main()
