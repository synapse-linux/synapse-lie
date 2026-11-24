# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
import unittest

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result
review=load('wave_scale','review-hc-moe-wave-scale.py')
base=load('register_tests','test-hc-moe-register-even-review.py')

def records():
    rows=base.records()
    for row in rows:
        if 'register_even' in row:row['wave_scale']=row.pop('register_even')
    rows[-1:-1]=[dict(graph_binding=v,argument_values_checked=16,
        pointer_values_checked=11,grid=[2048,1,1],block=[256,1,1],gate_stride=513,
        used=10,parts=3,hidden=2560,eps_bits=897988541,
        in_place_next=True,distinct_function=True)for v in range(2)]
    return rows

class WaveScale(unittest.TestCase):
    def test_complete_and_slow(self):
        rows=records()
        next(r for r in rows if r.get('timing_round')==4 and r['wave_scale'])['milliseconds']=20
        cases,result=review.protocol(rows)
        self.assertEqual(len(cases),12)
        self.assertEqual(result['samples_ms']['candidate'][2],10)
        self.assertEqual(result['discarded_samples'],0)
    def test_graph_refusals(self):
        fields={'argument_values_checked':15,'pointer_values_checked':10,
            'grid':[2049,1,1],'block':[1024,1,1],'gate_stride':257,'used':9,
            'parts':2,'hidden':2559,'eps_bits':0,'in_place_next':False,
            'distinct_function':False}
        for variant in range(2):
            for field,bad in fields.items():
                with self.subTest(variant=variant,field=field):
                    rows=records();next(r for r in rows if r.get('graph_binding')==variant)[field]=bad
                    with self.assertRaises(AssertionError):review.protocol(rows)
        for variant in range(2):
            rows=records();rows=[r for r in rows if r.get('graph_binding')!=variant]
            with self.assertRaises(AssertionError):review.protocol(rows)
    def test_parent_refusals_remain(self):
        for key in ['graph_replay','timed_output_round','timing_round','case']:
            rows=records();rows.pop(next(i for i,r in enumerate(rows)if key in r))
            with self.assertRaises(AssertionError):review.protocol(rows)

if __name__=='__main__':unittest.main()
