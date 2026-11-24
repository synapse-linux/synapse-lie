# SPDX-License-Identifier: MIT
"""Compile the actual C17 GPU client; execute only its independent CPU oracle."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

HOME = Path(__file__).resolve().parent
ROOT = HOME.parents[1]
OUT = HOME / 'numerical-client-controls'
assert all(os.environ.get(k) == '-1' for k in
           ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
OUT.mkdir(exist_ok=False)
records = []
def command(name, argv, expected=0):
    with (OUT / (name+'.stdout')).open('xb') as stdout, \
         (OUT / (name+'.stderr')).open('xb') as stderr:
        result = subprocess.run(argv, cwd=ROOT, stdout=stdout, stderr=stderr, timeout=90)
    records.append(dict(name=name, argv=list(map(str,argv)), actual_exit_code=result.returncode,
                        expected_exit_code=expected))
    with (OUT/'commands.json').open('w') as stream:
        json.dump(records, stream, indent=2);stream.write('\n')
    assert result.returncode == expected, name

cc = shutil.which('cc')
assert cc
flags = [cc,'-std=c17','-g','-Wall','-Wextra','-Werror','-fno-fast-math','-ffp-contract=off',
         '-Iinclude','-Itools/qualification']
unit = 'tests/test_qwen_f32_stack_oracle.c'
client = 'tools/qualification/qwen_f32_stack_gpu.c'
command('compiler-version',[cc,'--version'])
command('normal-compile',[*flags,'-O2',unit,'-lm','-o',OUT/'oracle-normal'])
command('normal-run',[OUT/'oracle-normal'])
command('sanitized-compile',[*flags,'-O1','-fsanitize=address,undefined','-fno-omit-frame-pointer',
    '-fno-pie','-no-pie',unit,'-lm','-o',OUT/'oracle-sanitized'])
command('sanitized-run',[OUT/'oracle-sanitized'])
command('actual-GPU-client-object',[*flags,'-O2','-c',client,'-o',OUT/'actual-GPU-client.o'])
command('fast-math-refused',[*flags,'-ffast-math','-c',unit,'-o',OUT/'must-not-exist.o'],expected=1)
assert not (OUT/'must-not-exist.o').exists()
assert 'The original-F32 qualification oracle requires finite/IEEE checks' in \
       (OUT/'fast-math-refused.stderr').read_text()
sources = [unit,client,'tools/qualification/qwen_f32_stack_oracle.h','CMakeLists.txt',
    'include/lie/hip_gpu_graphs.h','include/lie/hip_gpu_resources.h','include/lie/hip_gpu_transfers.h',
    'include/lie/hip_qwen_matrix.h','include/lie/hip_qwen_small.h','include/lie/qwen_blas.h',
    'include/lie/qwen_matrix.h','include/lie/gpu_resources.h','include/lie/gpu_transfers.h',
    'include/lie/gpu_graphs.h','include/lie/matrix_runtime.h','include/lie/status.h']
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
value = dict(schema='lie.original-F32-numerical-client-host-controls.v1',passed=True,
    source_sha256={name:sha(ROOT/name)for name in sources},commands=records,
    actual_GPU_client_object_sha256=sha(OUT/'actual-GPU-client.o'),
    actual_GPU_client_compiled=True,actual_GPU_client_linked=False,
    normal_and_sanitized_CPU_oracle_executed=True,
    controls=['independent asymmetric direct dots','all105row/epoch positive cases',
              'corrupt final output','NaN output','changed input','F16-underflow substitution',
              'nonfinite original weight','all2560basis columns covered','fast-math refusal'],
    cmake_executable=shutil.which('cmake'),ctest_executable=shutil.which('ctest'),
    CTest_executed=False,original_model_payload_read=False,GPU_used=False,
    GPU_numerics_or_graphs_or_images_qualified=False,
    model_quality_or_performance_qualified=False,future_grant=False)
with (HOME/'numerical-client-host-controls.json').open('x') as stream:
    json.dump(value,stream,indent=2);stream.write('\n')
print(json.dumps(dict(passed=True,actual_GPU_client_compiled=True,
                     actual_GPU_client_linked=False,commands=len(records),GPU_used=False)))
