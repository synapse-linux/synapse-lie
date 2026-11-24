# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
import unittest
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('q2_grid4',P/'q2-grid4-compose.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
canonical=(P.parents[1]/'kernels/hip/qwen_flash/routed.hpp').read_bytes()
class Compose(unittest.TestCase):
    def test_coordinate_only_reverse(self):
        out,proof=m.compose(canonical)
        self.assertTrue(proof['reverse_exact'])
        s=out.decode().replace('RoutedQ2Grid4Kernel','RoutedQ2HalfStorageKernel',1)
        s=s.replace(m.AFTER_TILE,m.BEFORE_TILE,1).replace(m.AFTER_FEATURE,m.BEFORE_FEATURE,1)
        s=s.replace(m.AFTER_COUNT,m.BEFORE_COUNT,1)
        self.assertEqual(s.encode(),canonical)
    def test_coordinate_drift_refused(self):
        for old,new in [(m.BEFORE_TILE,m.BEFORE_TILE+'\n  auto hidden=blockIdx.x;'),
                        (m.BEFORE_FEATURE,m.BEFORE_FEATURE.replace('blockIdx.x','gridDim.x')),
                        (m.BEGIN,m.BEGIN.replace('Kernel','ChangedKernel'))]:
            with self.assertRaises(ValueError):m.compose(canonical.replace(old.encode(),new.encode()))
    def test_fixture_keeps_full_oracles(self):
        out=m.fixture((P/'q2-wave-gpu.cpp').read_bytes()).decode()
        for token in ['q2_full_array_proof','Expected exactly two captured kernels',
                      'Captured borrowed argument differs','dependency_binding',
                      'cases==33&&graphs==3&&refusals==112&&timings==16',
                      'get(dw,hw.size())==hw','RoutedQ2Grid4Kernel','lie_qualify_q2_grid4']:
            self.assertIn(token,out)
        self.assertNotIn('RoutedQ2CodeGlobal32Kernel',out)
        self.assertNotIn('lie_hip_qwen_routed_code_reuse',out)
        self.assertIn('Captured descriptor count differs',out)
        self.assertIn('grid_count_binding',out)
if __name__=='__main__':unittest.main()
