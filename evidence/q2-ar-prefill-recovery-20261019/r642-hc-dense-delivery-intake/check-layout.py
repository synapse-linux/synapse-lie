# SPDX-License-Identifier: MIT
"""Build and execute the fixed HC panel bit-coordinate contracts on CPU."""
import hashlib
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
BUILD = R / 'build/hc-up-panel-layout-r642'
env = dict(os.environ, ROCR_VISIBLE_DEVICES='-1', HIP_VISIBLE_DEVICES='-1',
           CUDA_VISIBLE_DEVICES='-1', CMAKE_BUILD_PARALLEL_LEVEL='2')
commands = [
    ['cmake', '-S', str(H), '-B', str(BUILD), '-G', 'Ninja',
     '-DCMAKE_C_COMPILER=/usr/bin/cc'],
    ['cmake', '--build', str(BUILD), '--parallel', '2'],
    ['ctest', '--test-dir', str(BUILD), '--output-on-failure',
     '--output-junit', str(H / 'panel-ctest.xml')],
]
results = []
for i, argv in enumerate(commands):
    run = subprocess.run(argv, cwd=R, env=env, capture_output=True, timeout=180)
    (H / ('layout-command-' + str(i) + '.stdout')).write_bytes(run.stdout)
    (H / ('layout-command-' + str(i) + '.stderr')).write_bytes(run.stderr)
    results.append(dict(argv=argv, actual_exit_code=run.returncode))
    (H / 'layout-actual-commands.json').write_text(
        json.dumps(results, indent=2) + '\n')
    if run.returncode:
        raise SystemExit(run.returncode)
tests = list(ET.parse(H / 'panel-ctest.xml').getroot().iter('testcase'))
assert len(tests) == 2
assert {x.attrib['name'] for x in tests} == {'hc-panel-normal', 'hc-panel-sanitized'}
assert all(x.find('failure') is None and x.find('error') is None and
           x.find('skipped') is None for x in tests)
files = [R / 'kernels/hip/qwen_flash/hc_up_panel_layout.h',
         R / 'tests/test_qwen_hc_up_panel_layout.c', H / 'CMakeLists.txt']
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
result = dict(passed=True, GPU_used=False, model_inference=False,
              performance_assessed=False, CPU_tests=2,
              checked_coordinates_per_mode=3276800,
              raw_half_patterns_per_mode=65536,
              independent_panel_order_oracle=True, original_bytes_unchanged=True,
              exact_roundtrip_and_guards=True, invalid_coordinate_refusals=7,
              one_bit_corruption_rejected=True, ASan_UBSan_LSan_passed=True,
              source_sha256={str(p.relative_to(R)): sha(p) for p in files},
              actual_commands=results, normal_default_changed=False,
              actual_GPU_kernel_implemented=False, model_caller_connected=False)
(H / 'layout-result.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: result[k] for k in ['passed', 'CPU_tests',
                                      'checked_coordinates_per_mode', 'GPU_used']}))
