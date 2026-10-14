# SPDX-License-Identifier: MIT
"""Source counterexamples only; no GPU execution or numerical model claims."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'tools/import-gdn-io-kernels.py'
SOURCE = 'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/gdn_io.cu'
NATIVE = 'kernels/cuda/gdn_multi_io.cu'


class Fidelity(unittest.TestCase):
    def invoke(self, name=None, before=None, after=None):
        with tempfile.TemporaryDirectory(prefix='lie-gdn-io-source-') as tmp:
            base = Path(tmp)
            for path in (SOURCE, NATIVE, 'CMakeLists.txt'):
                data = (ROOT / path).read_text()
                if path == name:
                    self.assertIn(before, data)
                    data = data.replace(before, after, 1)
                target = base / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(data)
            return subprocess.run([sys.executable, '-B', str(SCRIPT), '--root', str(base)],
                                  capture_output=True, text=True)

    def test_complete_original(self):
        result = self.invoke()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_counterexamples(self):
        cases = (
            (NATIVE, "? a_log[hv] :", "? -expf(a_log[hv]) :"),
            (NATIVE, 'src - (TAPS - 1)', 'src - TAPS'),
            (NATIVE, '__shfl_xor_sync', '__shfl_down_sync'),
            (NATIVE, 'g[r * NV + hv] = expf(', 'g[r * NV + hv] = exp2f('),
            (NATIVE, 'bf(sigmoidf_(b))', 'sigmoidf_(b)'),
            (NATIVE, 'if constexpr (GUARDED) { if (*guard) return; }', 'if constexpr (GUARDED) { (void)guard; }'),
            (NATIVE, 'NK + NV), 128, 0, stream', 'NK + NV), 256, 0, stream'),
            (NATIVE, 'NV), 128, 0, stream', 'NV), 256, 0, stream'),
            (NATIVE, 'launch<16,48,false>', 'launch<8,48,false>'),
            (NATIVE, 'ptr<float>(a,LIE_GDN_IO_DT_BIAS)', 'ptr<float>(a,LIE_GDN_IO_A_LOG)'),
            (NATIVE, 'if (device != a->launch.device)', 'if (false)'),
            (SOURCE, 'constexpr int DK = 128', 'constexpr int DK = 64'),
            ('CMakeLists.txt', 'target_compile_options(lie_cuda_gdn_io PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false>)',
             'target_compile_options(lie_cuda_gdn_io PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=true>)'),
        )
        for path, before, after in cases:
            with self.subTest(before=before):
                result = self.invoke(path, before, after)
                self.assertEqual(result.returncode, 1, result.stdout)


if __name__ == '__main__':
    unittest.main()
