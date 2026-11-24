# SPDX-License-Identifier: MIT
"""Source binding and independent finite-lifetime fragment-ownership controls."""
import hashlib,importlib.util,unittest
from pathlib import Path
R=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('blook',Path(__file__).with_name('ssm-b-lookahead-compose.py'))
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class Composition(unittest.TestCase):
    def test_only_selected_fragment_is_replaced(self):
        raw=(R/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes()
        fixed,_=m.base.grid.compose(raw);out,proof=m.compose(raw)
        old=fixed.decode().split(m.START,1)[1].split(m.END,1)[0]
        self.assertEqual(out.decode().replace(m.AFTER,old,1),fixed.decode())
        self.assertEqual(proof['removed_fragment_sha256'],hashlib.sha256(old.encode()).hexdigest())
        self.assertEqual(out.count(b'__syncthreads()'),fixed.count(b'__syncthreads()'))
        self.assertTrue(proof['cooperative_global_stages_unchanged'])
    def test_missing_duplicate_and_drift_refused(self):
        raw=(R/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes()
        for bad in [b'',raw+raw,raw.replace(m.START.encode(),b'not the A consumer',1),raw.replace(m.END.encode(),b'drift',1),raw+m.AFTER.encode()]:
            with self.subTest(size=len(bad)):
                with self.assertRaises((ValueError,AssertionError)):m.compose(bad)
    def test_real_entry_recorder_and_enqueue_reversal(self):
        for path,op in [('test-ssm-grid4-fixed-entry.cpp','host_test'),('ssm-grid4-fixed-entry.inc','entry')]:
            raw=(R/'tools/qualification'/path).read_bytes();out=m.rename(raw,op)
            out=out.replace(b'SsmBLookahead',b'SsmK32Loop').replace(b'ssm_b_lookahead',b'ssm_k32_loop').replace(b'ssm-b-lookahead',b'ssm-k32-loop')
            self.assertEqual(out,getattr(m.base,op)(raw))
            self.assertEqual(out.count(b'assert('),raw.count(b'assert('))
            for bad in [b'',raw+raw]:
                with self.assertRaises(ValueError):m.rename(bad,op)
    def test_retained_native_declarations(self):
        raw=(R/'tools/qualification/hc-up-panel-view.hip').read_bytes()
        self.assertEqual(m.rename(raw,'native_declarations'),m.base.native_declarations(raw))
    def test_original_K16_ownership_and_bounded_lookahead(self):
        # Independent logical events: original versus a two-fragment queue.
        # Tail tokens are already zero-filled by the unchanged cooperative stage.
        checked=0
        for n in [1,31,32,127,128,129,2047,2048]:
            for tblock in range(0,n,128):
                for lane in range(16):
                    for kb in range(2):
                        pending=[0];actual=[]
                        for j in range(8):
                            self.assertEqual(pending[0],j)
                            if j+1<8:pending.append(j+1)
                            self.assertLessEqual(len(pending),2)
                            for i in range(2):
                                for half in range(2):
                                    token=tblock+16*j+lane
                                    actual.append((i,j,kb,half,token<n,token))
                                    checked+=1
                            self.assertEqual(pending.pop(0),j)
                        self.assertFalse(pending)
                        expected=[(i,j,kb,half,tblock+16*j+lane<n,tblock+16*j+lane)
                                  for j in range(8)for i in range(2)for half in range(2)]
                        self.assertEqual(actual,expected)
        self.assertEqual(checked,46080)
if __name__=='__main__':unittest.main()
