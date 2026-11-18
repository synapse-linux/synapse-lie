# SPDX-License-Identifier: MIT
import hashlib,json,struct,tempfile,unittest
from pathlib import Path
import topk_saved_review as r

class SavedReplay(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.raw=struct.pack('<16f',*reversed(range(16)));self.ids=struct.pack('<5i',*range(5))
        self.packet=self.root/'scores.bin';self.packet.write_bytes(struct.pack('<4I',0x31524b54,1,16,5)+self.raw)
        self.binding=[dict(ordinal=12,score_sha256=hashlib.sha256(self.raw).hexdigest(),membership_sha256=hashlib.sha256(self.ids).hexdigest())]
        (self.root/'case-0.json').write_text(json.dumps(dict(cols=16,rows=32,k=5,pattern=5,repeats=16)))
        (self.root/'case-0-input.f32').write_bytes(self.raw*32)
        for i in range(16):(self.root/f'case-0-repeat-{i}.i32').write_bytes(self.ids*32)
    def tearDown(self):self.temp.cleanup()
    def test_exact(self):
        a=r.review(self.root,self.packet,self.binding);c=r.compare(a,a)
        self.assertTrue(c['all_memberships_repeatable']);self.assertEqual(c['cases'][0]['matches_original_capture'],1024)
    def test_invalid_ids(self):
        f=self.root/'case-0-repeat-0.i32';original=f.read_bytes()
        for value in [1,15,16,-1]:
            b=bytearray(original);struct.pack_into('<i',b,0,value);f.write_bytes(b)
            with self.assertRaises(ValueError):r.review(self.root,self.packet,self.binding)
    def test_input_or_binding_changed(self):
        self.binding[0]['score_sha256']='0'*64
        with self.assertRaises(ValueError):r.review(self.root,self.packet,self.binding)
        self.binding[0]['score_sha256']=hashlib.sha256(self.raw).hexdigest()
        (self.root/'case-0-input.f32').write_bytes(self.raw*31)
        with self.assertRaises(ValueError):r.review(self.root,self.packet,self.binding)
    def test_incomplete(self):
        (self.root/'case-0-repeat-15.i32').unlink()
        with self.assertRaises(OSError):r.review(self.root,self.packet,self.binding)
    def test_packet(self):
        original=self.packet.read_bytes()
        for changed in [b'',original[:-1],original+b'x',struct.pack('<2I',0,1)+original[8:],struct.pack('<2I',0x31524b54,9)+original[8:]]:
            self.packet.write_bytes(changed)
            with self.assertRaises(ValueError):r.packet(self.packet)
    def test_order_separate(self):
        a=r.review(self.root,self.packet,self.binding)
        (self.root/'case-0-repeat-0.i32').write_bytes(struct.pack('<5i',*reversed(range(5)))*32)
        b=r.review(self.root,self.packet,self.binding)
        self.assertEqual(b['cases'][0]['distinct_raw_orders'],2)
        self.assertTrue(r.compare(a,b)['all_memberships_repeatable'])

if __name__=='__main__':unittest.main()
