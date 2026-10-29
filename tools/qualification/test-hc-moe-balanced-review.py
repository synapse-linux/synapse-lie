# SPDX-License-Identifier: MIT
"""Counterexamples preserve the inherited numerical/graph/timing contract."""
import copy
import importlib.util
from pathlib import Path
import unittest

def load(name,file):
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name(file))
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result)
    return result

review=load('balanced_review','review-hc-moe-balanced.py')
base=load('fence_parent_tests','test-hc-moe-wave-scale-review.py')
def records():
    result=base.records()
    for row in result:
        if 'wave_scale'in row:row['balanced_prepare']=row.pop('wave_scale')
    return result

class Contract(unittest.TestCase):
    def test_complete_and_slow_sample_retained(self):
        rows=records()
        next(row for row in rows if row.get('timing_round')==4 and row['balanced_prepare'])['milliseconds']=20
        cases,timing=review.protocol(rows)
        self.assertEqual(len(cases),12)
        self.assertEqual(timing['samples_ms']['candidate'][2],10)
        self.assertEqual(timing['discarded_samples'],0)

    def test_labels_and_original_refusals(self):
        for variant in ['mixed','missing','old-only','not-bool']:
            rows=records();row=next(r for r in rows if 'timing_round'in r)
            if variant=='mixed':row['wave_scale']=row['balanced_prepare']
            elif variant=='missing':row.pop('balanced_prepare')
            elif variant=='old-only':row['wave_scale']=row.pop('balanced_prepare')
            else:row['balanced_prepare']=1
            with self.assertRaises((AssertionError,KeyError)):review.protocol(rows)
        for key in ['case','graph_binding','graph_replay','timed_output_round','timing_round']:
            rows=records();rows.pop(next(i for i,row in enumerate(rows)if key in row))
            with self.assertRaises(AssertionError):review.protocol(rows)
        rows=records();next(r for r in rows if 'graph_binding'in r)['block']=[1024,1,1]
        with self.assertRaises(AssertionError):review.protocol(rows)

if __name__=='__main__':unittest.main()
