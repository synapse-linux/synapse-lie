# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
import unittest
R=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('hc_panel_compose',Path(__file__).with_name('hc-up-panel-compose.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class Composition(unittest.TestCase):
    def test_both_canonical_bodies_and_anchor_refusals(self):
        for kind,name in [('deferred','hc_mix_deferred_body.inc'),('view','f16_projection_body.inc')]:
            raw=(R/'kernels/hip/qwen_flash'/name).read_bytes()
            body,proof=module.compose(raw,kind)
            self.assertNotEqual(raw,body)
            self.assertEqual(2,proof['reversible_address_edits'])
            self.assertTrue(proof['reverse_projection_exact'])
            self.assertFalse(proof['arithmetic_or_barriers_changed'])
            for malformed in [raw+b'\0',raw.replace(b'a_ptr[p] = w_bytes +',b'a_ptr[p] = w_bytes + 0 +'),
                              raw+raw,body,raw.replace(b'a_ptr[p] + static_cast<std::size_t>(kb) * 64);',b'changed')]:
                with self.assertRaises(ValueError):module.compose(malformed,kind)
        with self.assertRaises(ValueError):module.compose(b'','other')

if __name__=='__main__':unittest.main()
