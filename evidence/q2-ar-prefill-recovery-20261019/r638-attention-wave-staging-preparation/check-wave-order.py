# SPDX-License-Identifier: MIT
"""Inspect emitted wavefront ordering IR using the actual compile flags."""
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
commands = json.loads((R / 'build/attention-wave-staging-r638/compile_commands.json').read_bytes())
row = next(x for x in commands if x['file'].endswith('/attention-wave-staging.hip'))
argv = shlex.split(row['command'])
at = argv.index('-o')
del argv[at:at + 2]
argv.remove('-c')
output = H / 'candidate-device.ll'
argv += ['-S', '-emit-llvm', '--offload-device-only', '-o', str(output)]
child = subprocess.run(argv, cwd=row['directory'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
(H / 'wave-order-compiler.log').write_bytes(child.stdout)
(H / 'wave-order-command.json').write_text(json.dumps(dict(argv=argv, actual_exit_code=child.returncode), indent=2) + '\n')
assert child.returncode == 0, child.stdout.decode(errors='replace')[-4000:]
text = output.read_text()
functions = re.findall(r'^define [^\n]*@([^\s(]+)\([^\n]*\)[^\n]*\{\n(.*?)^\}', text, re.M | re.S)
rows = []
for symbol, body in functions:
    if 'WmmaWaveOwnedKAttentionKernel' not in symbol:
        continue
    release = len(re.findall(r'fence syncscope\("wavefront"\) release', body))
    acquire = len(re.findall(r'fence syncscope\("wavefront"\) acquire', body))
    wave = body.count('call void @llvm.amdgcn.wave.barrier(')
    block = body.count('call void @llvm.amdgcn.s.barrier(')
    assert release == acquire == wave == 1 and block == 6, (symbol, release, acquire, wave, block)
    first = body.index('fence syncscope("wavefront") release')
    middle = body.index('call void @llvm.amdgcn.wave.barrier(', first)
    last = body.index('fence syncscope("wavefront") acquire', middle)
    assert first < middle < last
    rows.append(dict(symbol=symbol, release_fences=release, acquire_fences=acquire,
                     wave_barrier_intrinsics=wave, retained_block_barrier_intrinsics=block))
assert len(rows) == 2
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
header = Path('/opt/rocm/include/hip/amd_detail/amd_warp_sync_functions.h')
result = dict(passed=True, GPU_used=False, source_sha256=sha(R / 'tools/qualification/attention-wave-staging.hip'),
              shared_body_sha256=sha(R / 'kernels/hip/qwen_flash/attention_wmma.hpp'),
              installed_wave_sync_header_sha256=sha(header), compiler_IR_sha256=sha(output),
              variants=rows, actual_GPU_memory_order_qualified=False,
              scope='Compiled wavefront release/barrier/acquire ordering, not runtime correctness or speed',
              checker_sha256=sha(Path(__file__)))
(H / 'wave-order-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, compiled_wave_order_variants=len(rows))))
