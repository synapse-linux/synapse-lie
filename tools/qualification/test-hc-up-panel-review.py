# SPDX-License-Identifier: MIT
import copy
import importlib.util
from pathlib import Path
import unittest
import numpy as np
spec=importlib.util.spec_from_file_location('hc_panel_review',Path(__file__).with_name('review-hc-up-panel.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class Review(unittest.TestCase):
    def test_raw_panel_full_coordinates_and_corruption(self):
        g=16;n=m.ELEMENTS
        a=np.full(n+2*g,0xa5a5,dtype='<u2')
        index=np.arange(n,dtype=np.uint32)
        a[g:-g]=((index*40503)^((index>>16)*7919)).astype('<u2')
        b=np.full_like(a,0xa5a5)
        b[g:-g]=a[g:-g].reshape(4,2560,320).transpose(1,0,2).reshape(40,256,10,32).transpose(0,2,1,3).reshape(-1)
        m.panel_pair(a.tobytes(),b.tobytes(),g,0)
        for at in (0,g,g+31,g+8192,len(b)-1):
            bad=b.copy();bad[at]^=1
            with self.assertRaises(ValueError):m.panel_pair(a.tobytes(),bad.tobytes(),g,0)
        with self.assertRaises(ValueError):m.panel_pair(a.tobytes(),a.tobytes(),g,0)
        with self.assertRaises(ValueError):m.panel_pair(a.tobytes(),b.tobytes()[:-2],g,0)
        with self.assertRaises(ValueError):m.panel_pair(a.tobytes(),b.tobytes(),g,1)

    @staticmethod
    def timing():
        result=[]
        for c in range(3):
            for s in range(2):
                for r in range(8):result.append(dict(timing=len(result),cell=c,scope=s,round=r,bank=r%3,
                    first=r%2,warmup=r<2,calls=32,native_ms=32.,panel_ms=31.,full_outputs_equal=True))
        return result
    def test_matched_scope_orders_and_all_samples(self):
        rows=self.timing();result=m.timings(rows)
        self.assertEqual(len(result),6)
        self.assertTrue(all(x['native_ms']==1 and x['panel_ms']==31/32 and x['favorable_pairs']==6 for x in result))
        self.assertTrue(all(len(x['all_warmup_and_measured_pairs'])==8 and len(x['orders'])==2 for x in result))
        cold=copy.deepcopy(rows)
        for x in cold:
            if x['warmup']:x['native_ms']=1e8;x['panel_ms']=1
        self.assertEqual([x['latency_change_percent'] for x in result],
            [x['latency_change_percent'] for x in m.timings(cold)])
        for key,value in [('timing',999),('cell',3),('scope',2),('round',7),('bank',2),
            ('first',1),('warmup',False),('calls',31),('full_outputs_equal',False),
            ('native_ms',0),('panel_ms',float('nan')),('panel_ms',True),('native_ms','32')]:
            bad=copy.deepcopy(rows);bad[0][key]=value
            with self.assertRaises(ValueError):m.timings(bad)
        for bad in [rows[:-1],rows+[rows[-1]],list(reversed(rows))]:
            with self.assertRaises(ValueError):m.timings(bad)
    def test_case_extent_and_injection_inventory(self):
        x=m.records();self.assertEqual(len(x),35)
        self.assertEqual(sum(v[3] for v in x),16)
        self.assertEqual({v[0] for v in x},{96,127,128,129,2047,2048,2049})

if __name__=='__main__':unittest.main()
