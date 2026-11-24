# SPDX-License-Identifier: MIT
import importlib.util,unittest
from pathlib import Path
R=Path(__file__).resolve().parents[2]
s=importlib.util.spec_from_file_location('current_stages',Path(__file__).with_name('ssm-current-stages-compose.py'))
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Composition(unittest.TestCase):
 def test_reversal_and_chronological_markers(self):
  raw=(R/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes();out,p=m.compose(raw)
  text=out.decode()
  for a,b in reversed(m.EDITS):text=text.replace(b,a,1)
  self.assertEqual(text.encode(),raw);self.assertEqual(p['marker_count'],4)
  self.assertEqual(out.count(b'__syncthreads()'),raw.count(b'__syncthreads()'))
  positions=[out.index(('SsmCurrentStageMark(stamps,'+str(i)+',').encode())for i in range(4)]
  self.assertEqual(positions,sorted(positions))
 def test_missing_duplicate_or_moved_anchors_refused(self):
  raw=(R/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes()
  for a,b in m.EDITS:
   for bad in [raw.replace(a.encode(),b'drift',1),raw+a.encode(),raw+b.encode()]:
    with self.subTest(anchor=a[:20]):
     with self.assertRaises((ValueError,AssertionError)):m.compose(bad)
 def test_current_host_reversal_and_rejection(self):
  raw=(R/'tools/qualification/ssm-wave16-gpu.cpp').read_bytes();out=m.host(raw)
  self.assertEqual(out.count(b'ParentSsm('),raw.count(b'ParentSsm('))
  self.assertEqual(out.count(b'require('),raw.count(b'require('))
  self.assertIn(b'LIE_SSM_CURRENT_STAGE_MARKS',out)
  for bad in [b'',raw+raw,raw.replace(b'16*64*8*(kBufferStages?4:3)-1',b'wrong-size')]:
   with self.assertRaises((ValueError,AssertionError)):m.host(bad)
if __name__=='__main__':unittest.main()
