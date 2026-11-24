# SPDX-License-Identifier: MIT
"""Require exact reversible address edits without an independent numerical clone."""
import importlib.util,unittest
from pathlib import Path
H=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('colour',H/'ssm-lds-colour-compose.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Compose(unittest.TestCase):
 def test_actual_body_and_rejected_changes(self):
  raw=(H.parents[1]/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes()
  out,p=m.compose(raw);self.assertTrue(p['reverse_projection_exact']);self.assertEqual(p['reversible_edits'],4)
  self.assertEqual(out.count(b'lie_ssm_lds_colour('),4)
  for old,new in m.EDITS:
   for bad in [raw.replace(old.encode(),b'changed-anchor',1),raw+b'\n'+old.encode(),raw+b'\n'+new.encode()]:
    with self.assertRaises(AssertionError):m.compose(bad)
if __name__=='__main__':unittest.main()
