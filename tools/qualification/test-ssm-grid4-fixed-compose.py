# SPDX-License-Identifier: MIT
import importlib.util,unittest
from pathlib import Path
R=Path(__file__).resolve().parents[2]
s=importlib.util.spec_from_file_location('grid4_compose',Path(__file__).with_name('ssm-grid4-fixed-compose.py'))
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
class Composition(unittest.TestCase):
 def test_actual_canonical(self):
  raw=(R/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes();body,proof=m.compose(raw)
  self.assertTrue(proof['reverse_projection_exact']);self.assertFalse(proof['numerical_values_or_order_changed'])
  self.assertEqual(body.decode().replace(m.AFTER,m.BEFORE,1),raw.decode())
 def test_invalid_anchors(self):
  raw=(R/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes()
  for bad in [b'',raw.replace(m.BEFORE.encode(),b'',1),raw+m.BEFORE.encode(),raw+m.AFTER.encode(),raw+b'\ngridDim.x\n']:
   with self.subTest(bytes=len(bad)):
    with self.assertRaises((AssertionError,ValueError)):m.compose(bad)
 def test_exact_qualified_declaration_without_private_entry(self):
  raw=(R/'tools/qualification/ssm-grid4-fixed-probe.hip').read_bytes()
  declaration=m.kernel_declaration(raw)
  self.assertEqual(declaration,raw.split(b'#include "lie/qwen_ssm_grid.h"\n',1)[1].split(b'#include "ssm-grid4-fixed-entry.inc"',1)[0])
  self.assertNotIn(b'attention_fixed_surface.hip',declaration)
  self.assertNotIn(b'lie_qualify_ssm_grid4_fixed',declaration)
  self.assertEqual(declaration.count(b'#include "ssm-grid4-fixed-body.inc"'),1)
 def test_refuse_incomplete_or_duplicate_declarations(self):
  raw=(R/'tools/qualification/ssm-grid4-fixed-probe.hip').read_bytes()
  for bad in [b'',raw+raw,raw.replace(b'#include "ssm-grid4-fixed-entry.inc"',b''),
      raw.replace(b'DenseF16SsmGrid4FixedKernel(',b'Unexpected('),raw+b'\nvoid extra();\n',
      raw.replace(b'#include "ssm-grid4-fixed-body.inc"',b'')]:
   with self.subTest(bytes=len(bad)):
    with self.assertRaises(ValueError):m.kernel_declaration(bad)
if __name__=='__main__':unittest.main()
