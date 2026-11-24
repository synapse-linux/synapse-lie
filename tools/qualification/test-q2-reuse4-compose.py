# SPDX-License-Identifier: MIT
import importlib.util,unittest
from pathlib import Path
P=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('reuse4_composition',P/'q2-reuse4-compose.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
canonical=(P.parents[1]/'kernels/hip/qwen_flash/routed.hpp').read_bytes()
class Compose(unittest.TestCase):
    def test_reversible_selector_only(self):
        out,proof=m.compose(canonical);prior,_=m.parent.compose(canonical)
        self.assertEqual(out.decode().replace(m.NEW,m.OLD,1).replace('RoutedQ2Reuse4Kernel','RoutedQ2Grid4Kernel',1).encode(),prior)
        self.assertTrue(proof['reverse_exact']);self.assertTrue(proof['native_without_expert_reuse'])
        self.assertFalse(proof['numerical_values_or_order_changed'])
    def test_existing_drift_controls(self):
        for a,b in [(m.parent.BEFORE_TILE,m.parent.BEFORE_TILE+'\n auto hidden=blockIdx.x;'),
                    (m.parent.BEFORE_FEATURE,m.parent.BEFORE_FEATURE.replace('blockIdx.x','gridDim.x'))]:
            with self.assertRaises(ValueError):m.compose(canonical.replace(a.encode(),b.encode()))
    def test_changed_descriptors_and_all_existing_oracles(self):
        out=m.fixture((P/'q2-wave-gpu.cpp').read_bytes()).decode()
        for token in ['q2_full_array_proof','Expected exactly two captured kernels',
                      'Captured borrowed argument differs','dependency_binding',
                      'cases==33&&graphs==3&&refusals==112&&timings==16',
                      'RoutedQ2Reuse4Kernel','lie_qualify_q2_reuse4',
                      'Captured descriptor count differs','routing_binding',
                      'stable_sort','std::reverse','tiles=original_tiles;put(dt,tiles);']:
            self.assertIn(token,out)
        self.assertNotIn('RoutedQ2Grid4Kernel',out)
        self.assertNotIn('lie_qualify_q2_grid4',out)
if __name__=='__main__':unittest.main()
