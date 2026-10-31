# SPDX-License-Identifier: MIT
"""Compile a host-only reference to the unchanged qualified device object."""
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2]
source=R/'kernels/hip/qwen_flash/attention_wave_residency.hip'
output=H/'attention_wave_residency.hip.o'
argv=['/opt/rocm/lib/llvm/bin/clang++','-x','hip','--offload-host-only',
      '--offload-arch=gfx1151','-std=c++20','-O2','-g','-Wall','-Wextra','-Werror',
      '-c',str(source),'-o',str(output)]
child=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(H/'residency-compile.log').write_bytes(child.stdout)
(H/'residency-command.json').write_text(json.dumps(dict(argv=argv,actual_exit_code=child.returncode),indent=2)+'\n')
if child.returncode:
    print(child.stdout.decode(errors='replace')[-4000:]);raise SystemExit(child.returncode)
symbols=subprocess.check_output(['nm','-u',str(output)],text=True)
(H/'residency-undefined-symbols.txt').write_text(symbols)
expected='_ZN3lie8qwen_hip9attention29WmmaWaveOwnedKAttentionKernelILj4ELj16ELb1ELb1ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj'
assert any(line.split()[-1]==expected for line in symbols.splitlines())
sections=subprocess.check_output(['readelf','-S','--wide',str(output)],text=True)
assert '.hip_fatbin'not in sections
result=dict(passed=True,GPU_used=False,host_only=True,new_device_image=False,
    external_qualified_kernel_symbol=expected,
    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    object_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
    actual_module_residency_verified=False,performance_assessed=False)
(H/'residency-proof.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
