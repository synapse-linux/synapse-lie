# SPDX-License-Identifier: MIT
"""Link exact R737 numerical objects into a private complete-output qualifier."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

workspace = Path(__file__).resolve().parent
assert all(os.environ.get(k) == '-1' for k in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
contract = json.loads((workspace / 'contract.json').read_text())
build = workspace / 'client-build'
configure = ['/usr/bin/cmake', '-S', str(workspace / 'tools/qualification/q8_cu_mode_component'),
    '-B', str(build), '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=Release',
    '-DCMAKE_HIP_ARCHITECTURES=gfx1151', '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
    '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
    '-DPython3_EXECUTABLE=/usr/bin/python3',
    '-DLIE_NATIVE_OBJECT=' + str(workspace / 'native.o'), '-DLIE_NATIVE_OBJECT_SHA256=' + contract['objects']['parent']['sha256'],
    '-DLIE_CANDIDATE_OBJECT=' + str(workspace / 'candidate.o'), '-DLIE_CANDIDATE_OBJECT_SHA256=' + contract['objects']['candidate']['sha256'],
    '-DLIE_Q8_CU_MODE_SYMBOL=' + contract['symbols']['candidate']]
commands = [configure, ['/usr/bin/cmake', '--build', str(build), '--parallel', '2'],
    ['/usr/bin/ctest', '--test-dir', str(build), '--output-on-failure', '--output-junit', str(workspace / 'ctest.xml')]]
rows = []
for index, argv in enumerate(commands):
    with (workspace / f'command-{index}.stdout').open('xb') as out, (workspace / f'command-{index}.stderr').open('xb') as err:
        child = subprocess.run(argv, cwd=workspace, stdout=out, stderr=err, timeout=600)
    rows.append(dict(argv=argv, actual_exit_code=child.returncode))
    (workspace / 'commands.json').write_text(json.dumps(rows, indent=2) + '\n')
    if child.returncode:
        raise SystemExit(child.returncode)
xml = ET.parse(workspace / 'ctest.xml').getroot()
cases = xml.findall('testcase')
assert len(cases) == 8
assert {case.attrib['name'] for case in cases} == {'q8-subwave-reader', 'q8-original-array-reader',
    'q8-subwave-client-CLI', 'q8-subwave-graph-normal', 'q8-subwave-graph-sanitized','q8-cu-mode-reader','q8-cu-mode-entry-normal','q8-cu-mode-entry-sanitized'}
assert not any(case.find(tag) is not None for case in cases for tag in ('failure', 'error', 'skipped'))
assert all(case.get('status', 'run') == 'run' for case in cases)
compiled = json.loads((build / 'compile_commands.json').read_text())
allowed = {'q8-k-row-pairs-gpu.cpp', 'capture-loaded-main.cpp', 'qwen_vector.c', 'test-q8-subwave-pairs-graph.c','test_qwen_q8_compact_scale_binding.cpp'}
assert compiled and all(Path(row['file']).name in allowed for row in compiled)
assert all(sha(workspace / (name + '.o')) == contract['objects'][role]['sha256']
           for role, name in (('parent', 'native'), ('candidate', 'candidate')))
sys.path.insert(0, str(workspace / 'tools/qualification'))
from hip_codeobjects import verify_expected_codeobjects
roles = {role: dict(path=str(workspace / ('expected-' + role + '.hsaco')),
    symbol=contract['symbols']['native' if role == 'parent' else 'candidate'],
    function_sha256=contract['images'][role]['function_sha256']) for role in ('parent', 'candidate')}
binary = build / 'lie-q8-cu-mode-qualify'
images = verify_expected_codeobjects(binary, workspace / 'binary-images', roles)
info = subprocess.run([str(binary), '--build-info'], capture_output=True, check=True, timeout=20)
(workspace / 'masked-build-info.stdout.json').write_bytes(info.stdout)
(workspace / 'masked-build-info.stderr').write_bytes(info.stderr)
receipt = dict(passed=True, GPU_used=False, GPU_masked=True, model_inference=False,
    actual_CTests=8, numerical_translation_units_compiled=0, selected_control_recompiled=False,
    candidate_recompiled=False, binary=dict(path='client-build/lie-q8-cu-mode-qualify',
        bytes=binary.stat().st_size, sha256=sha(binary), build_info=json.loads(info.stdout)),
    exact_linked_images=images, contract=contract, actual_GPU_numerics=False,
    actual_operator_timing=False, normal_default_changed=False, future_grant=False)
(workspace / 'qualifier-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_CTests=8, numerical_objects_recompiled=False, GPU_used=False)))
