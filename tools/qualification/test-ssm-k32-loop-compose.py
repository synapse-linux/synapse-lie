# SPDX-License-Identifier: MIT
import importlib.util,unittest
from pathlib import Path
R=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('k32_compose',Path(__file__).with_name('ssm-k32-loop-compose.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Composition(unittest.TestCase):
    def test_current_parent_reversal(self):
        raw=(R/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes();out,proof=m.compose(raw)
        fixed,_=m.grid.compose(raw)
        self.assertEqual(out.replace(m.AFTER.encode(),m.BEFORE.encode(),1),fixed)
        self.assertTrue(proof['reverse_projection_exact']);self.assertFalse(proof['barriers_or_load_ownership_changed'])
        self.assertEqual(out.count(b'__syncthreads()'),fixed.count(b'__syncthreads()'))
        self.assertEqual(out.count(b'Wmma('),fixed.count(b'Wmma('))
    def test_ambiguous_or_missing_loop_refused(self):
        raw=(R/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes()
        for bad in [b'',raw.replace(m.BEFORE.encode(),b'',1),raw+m.BEFORE.encode(),raw+m.AFTER.encode()]:
            with self.subTest(size=len(bad)):
                with self.assertRaises((ValueError,AssertionError)):m.compose(bad)
    def test_actual_entry_recorder_without_assertion_changes(self):
        raw=(R/'tools/qualification/test-ssm-grid4-fixed-entry.cpp').read_bytes();out=m.host_test(raw)
        self.assertEqual(out.count(b'assert('),raw.count(b'assert('))
        for a,b in [('DenseF16SsmK32LoopKernel','DenseF16SsmGrid4FixedKernel'),('lie_qualify_ssm_k32_loop','lie_qualify_ssm_grid4_fixed'),('ssm-k32-loop-entry.inc','ssm-grid4-fixed-entry.inc')]:out=out.replace(a.encode(),b.encode(),1)
        self.assertEqual(out,raw)
    def test_wrong_host_recorder_refused(self):
        raw=(R/'tools/qualification/test-ssm-grid4-fixed-entry.cpp').read_bytes()
        for bad in [b'',raw+raw,raw.replace(b'ssm-grid4-fixed-entry.inc',b'unrelated.inc')]:
            with self.subTest(size=len(bad)):
                with self.assertRaises(ValueError):m.host_test(bad)
    def test_actual_enqueue_source_reused_exactly(self):
        raw=(R/'tools/qualification/ssm-grid4-fixed-entry.inc').read_bytes();out=m.entry(raw)
        self.assertEqual(out.replace(b'lie_qualify_ssm_k32_loop',b'lie_qualify_ssm_grid4_fixed',1).replace(
            b'DenseF16SsmK32LoopKernel',b'DenseF16SsmGrid4FixedKernel',1),raw)
        for bad in [b'',raw+raw,raw.replace(b'lie_qualify_ssm_grid4_fixed',b'unrelated')]:
            with self.assertRaises(ValueError):m.entry(bad)
    def test_native_declarations_preserved_without_unrelated_host_entry(self):
        raw=(R/'tools/qualification/hc-up-panel-view.hip').read_bytes();out=m.native_declarations(raw)
        self.assertEqual(out,raw.split(b'#include "hc-up-panel-probe.h"\n',1)[1].split(
            b'extern "C" const void *lie_qualify_hcp_view_function(unsigned variant) {',1)[0])
        self.assertNotIn(b'lie_qualify_hcp_deferred_function',out)
        for bad in [b'',raw+raw,raw.replace(b'__global__ void HcQ8NormViewPanelMix(',b'__global__ void unrelated(')]:
            with self.assertRaises(ValueError):m.native_declarations(bad)
if __name__=='__main__':unittest.main()
