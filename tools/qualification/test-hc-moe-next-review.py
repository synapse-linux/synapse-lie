# SPDX-License-Identifier: MIT
import importlib.util,math,struct,unittest
from pathlib import Path
p=Path(__file__).with_name('review-hc-moe-next.py');s=importlib.util.spec_from_file_location('review',p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Review(unittest.TestCase):
 def test_array_corruption_and_nan(self):
  a=b'\xa5'*64+struct.pack('<4f',1,-1,0,2)+b'\xa5'*64
  self.assertEqual(len(m.exact_pair(a,a,4,4)),4)
  b=bytearray(a);b[64]^=1
  with self.assertRaises(AssertionError):m.exact_pair(a,b,4,4)
  b=bytearray(a);b[0]=0
  with self.assertRaises(AssertionError):m.exact_pair(b,b,4,4)
  b=a[:64]+struct.pack('<4f',1,float('nan'),0,2)+a[-64:]
  with self.assertRaises(AssertionError):m.exact_pair(b,b,4,4)
 def test_slow_sample_retained_and_missing_rejected(self):
  r=[dict(timing_round=j,fused=bool((j+i)&1),warmup=j<2,calls=2,milliseconds=2.)for j in range(8)for i in range(2)]
  next(x for x in r if x['timing_round']==4 and x['fused'])['milliseconds']=20
  out=m.timing(r);self.assertEqual(out['samples_ms']['candidate'][2],10);self.assertEqual(out['discarded_samples'],0)
  with self.assertRaises(AssertionError):m.timing(r[:-1])
if __name__=='__main__':unittest.main()
