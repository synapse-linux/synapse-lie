# SPDX-License-Identifier: MIT
"""Counterexamples for complete prefill fidelity; no GPU/model arithmetic."""
from pathlib import Path
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('third_party/tensorfold-v061-path/src/tensorfold/cuda/kernels/gdn_prefill.cu')
DEST = Path('kernels/cuda/gdn_prefill.cu')
BASE = {str(p): (ROOT / p).read_text() for p in (SOURCE, DEST, Path('CMakeLists.txt'))}
body = BASE[str(DEST)]
mutations = [
    ('prefetch-clamp', str(DEST), body.replace('min(t0 + st, W - 1)', 'max(t0 + st, W - 1)', 1)),
    ('prefetch-stage', str(DEST), body.replace('t0 + STEPS < W', 't0 + STEPS <= W', 1)),
    ('shared-alignment', str(DEST), body.replace('__shared__ __align__(16)', '__shared__ __align__(8)', 1)),
    ('fma-order', str(DEST), body.replace('__fmaf_rn(s[4 * j], kk.x, m[0])', 's[4 * j] * kk.x + m[0]', 1)),
    ('guard-position', str(DEST), body.replace('if constexpr (GUARDED) { if (*guard) return; }', 'if constexpr (GUARDED) { if (*guard) return; }\n    asm("trap;");', 1)),
    ('dispatch', str(DEST), body.replace('a->nv>=a->launch.sms', 'a->nv>a->launch.sms', 1)),
    ('upstream-identity', str(SOURCE), BASE[str(SOURCE)] + '// Changed upstream\n'),
    ('contraction-flags', 'CMakeLists.txt', BASE['CMakeLists.txt'].replace('target_compile_options(lie_cuda_gdn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false>)',
                                                                       'target_compile_options(lie_cuda_gdn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=true>)')),
]
record = {'scope': 'Source/dispatch checker counterexamples only', 'controls': [], 'exit_code': 0}
evidence = ROOT / 'evidence'
evidence.mkdir(exist_ok=True)
with tempfile.TemporaryDirectory(prefix='gdn-prefill-source-', dir=evidence) as directory:
    root = Path(directory)
    for name, content in BASE.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
    def check(name, expected):
        r = subprocess.run([sys.executable, '-B', str(ROOT / 'tools/import-gdn-prefill-kernels.py'), '--root', str(root)], capture_output=True, text=True)
        row = {'name': name, 'exit_code': r.returncode, 'stderr': r.stderr}
        record['controls'].append(row)
        if (r.returncode == 0) != expected:
            raise RuntimeError('Source checker accepted/rejected the wrong case: ' + name)
    check('original-control', True)
    for name, path, modified in mutations:
        if modified == BASE[path]:
            raise RuntimeError('Mutation did not change its operand')
        (root / path).write_text(modified)
        check(name, False)
        (root / path).write_text(BASE[path])
record.update(mutations_refused=len(mutations), gpu_run=False)
print(json.dumps(record))
