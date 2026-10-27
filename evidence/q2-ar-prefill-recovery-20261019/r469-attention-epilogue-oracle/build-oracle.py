# SPDX-License-Identifier: MIT
"""Build/test only the synthetic C17/C++20 FP64 epilogue oracle."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

H = Path(__file__).resolve().parent
R = H.parents[2]
B = R / 'build/attention-fixed-shape-oracle-r469'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--resume', action='store_true')
parser.add_argument('--record-stem')
args = parser.parse_args()
resume = args.resume
assert B.exists() is resume
assert all(os.environ.get(k) == '-1' for k in [
    'ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
commands = [
    ['cmake','-S',str(R/'tools/qualification/attention_fixed_shape_oracle'),
     '-B',str(B),'-DCMAKE_BUILD_TYPE=Debug'],
    ['cmake','--build',str(B),'--parallel','2'],
    ['ctest','--test-dir',str(B),'--output-on-failure']]
if resume:
    commands = commands[1:]
stem = args.record_stem or ('oracle-resume' if resume else 'oracle-step')
assert stem.isascii() and stem.replace('-', '').isalnum()
records = []
for index, argv in enumerate(commands):
    began = time.monotonic()
    with (H / (stem + '-' + str(index) + '.log')).open('xb') as output:
        result = subprocess.run(argv, cwd=R, stdout=output, stderr=subprocess.STDOUT,
                                timeout=300)
    records.append(dict(argv=argv, actual_exit_code=result.returncode,
                        elapsed_s=time.monotonic()-began))
    (H/(stem+'-commands.json')).write_text(json.dumps(records,indent=2)+'\n')
    print(json.dumps(records[-1]), flush=True)
    if result.returncode:
        raise SystemExit(result.returncode)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
files = ['tools/qualification/attention-fixed-shape-binding.h',
    'tools/qualification/attention-fixed-shape-data.h',
    'tools/qualification/attention-fixed-shape-oracle.h',
    'tools/qualification/test-attention-fixed-shape-oracle.c',
    'tools/qualification/test-attention-fixed-shape-oracle.cpp',
    'tools/qualification/attention_fixed_shape_oracle/CMakeLists.txt',
    'src/models/qwen_f16_projection.c','include/lie/qwen_f16_projection.h',
    'include/lie/hip_qwen_f16_projection.h','include/lie/qwen_device_rope.h']
result = dict(passed=True, CPU_only=True, GPU_used=False,
    model_inference=False, performance_assessed=False,
    numerical_kernel_changed=False, normal_default_changed=False,
    actual_CTest_exit_code=records[-1]['actual_exit_code'],
    tests=4, languages=['C17','C++20'], modes=['normal','ASan+UBSan+LSan'],
    source_sha256={name:sha(R/name)for name in files},
    model_caller_connected=False, actual_graph_observed=False,
    numerical_GPU_fixture_complete=False, future_grant=False)
result['builder_sha256'] = sha(Path(__file__))
result['synthetic_data_only'] = True
(H/'oracle-preparation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
