# SPDX-License-Identifier: MIT
"""Saved-file review controls, HOST only; no model or numerical forward."""
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import topk_rows_review as r

class SavedRows(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.n=2055;self.k=2051
        self.meta=dict(ordinal=0,layer=3,cols=self.n,rows=2,k=self.k,
                      score_offset=self.n*4,id_offset=self.k*4)
        self.receipt=dict(passed=True,records=1,pending=False,
                          graph_callback_installed=False,original_outputs_written=False)
        self.write()
    def tearDown(self):self.temp.cleanup()
    def write(self):
        (self.root/'observer.json').write_text(json.dumps(self.receipt))
        (self.root/'row-000.json').write_text(json.dumps(self.meta))
        (self.root/'row-000-scores.f32').write_bytes(struct.pack('<'+str(self.n)+'f',*([0.0]*self.n)))
        (self.root/'row-000-ids.i32').write_bytes(struct.pack('<'+str(self.k)+'i',*range(self.k)))
    def test_partial_tie(self):
        x=r.read_rows(self.root,1)[0]
        self.assertTrue(x['cutoff_tie_is_partial']);self.assertEqual(x['equal'],self.n)
    def test_incomplete_receipts(self):
        for key,value in [('passed',False),('pending',True),('records',0),
                          ('graph_callback_installed',True),('original_outputs_written',True)]:
            before=self.receipt.copy();self.receipt[key]=value;self.write()
            with self.assertRaises(ValueError):r.read_rows(self.root,1)
            self.receipt=before
    def test_invalid_rows(self):
        for key,value in [('layer',4),('cols',32769),('k',1),('rows',0),
                          ('ordinal',1),('score_offset',0),('id_offset',0)]:
            before=self.meta.copy();self.meta[key]=value;self.write()
            with self.assertRaises(ValueError):r.read_rows(self.root,1)
            self.meta=before
    def test_bad_values_and_ids(self):
        for mode in range(5):
            self.write()
            if mode<3:
                data=[0.0]*self.n;data[0]=[float('nan'),float('inf'),1.0][mode]
                if mode==2:
                    data[-1]=2.0
                (self.root/'row-000-scores.f32').write_bytes(struct.pack('<'+str(self.n)+'f',*data))
            else:
                data=list(range(self.k));data[-1]=0 if mode==3 else self.n
                (self.root/'row-000-ids.i32').write_bytes(struct.pack('<'+str(self.k)+'i',*data))
            with self.assertRaises(ValueError):r.read_rows(self.root,1)
    def test_saved_byte_lengths(self):
        for name in ['row-000-scores.f32','row-000-ids.i32']:
            self.write();path=self.root/name;path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):r.read_rows(self.root,1)
    def test_model_call_geometry(self):
        rows=[dict(ordinal=i,layer=3+4*(i%12),rows=464 if i>=180 else 2048,
                   cols=min((i//12+1)*2048,31232),equal=8,cutoff_tie_is_partial=True)
              for i in range(192)]
        with patch.object(r,'read_rows',return_value=rows):
            self.assertEqual(r.model(self.root)['last_batch_broad_partial_cutoff_rows'],12)
            rows[190]['rows']=2048
            with self.assertRaises(ValueError):r.model(self.root)

if __name__=='__main__':unittest.main()
