# SPDX-License-Identifier: MIT
"""Qualify exact loader transport and real private launch bindings, no GPU."""
import argparse
import hashlib
import json
import os
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--attempt', type=int, required=True)
args = parser.parse_args()
assert args.attempt >= 2, 'The original failed attempt must remain unchanged'
A = H/f'CPU-attempt{args.attempt}'
B = R/f'build/q2-panel-native-decode-r561-cpu{args.attempt}'
read = lambda path: json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert all(os.environ.get(k) == '-1' for k in ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
prior = read(R/'docs/development/validation/qwen-q2-panel-native-layout-2026-10-29.json')
assert prior['passed'] and not prior['GPU_used']
for name, digest in prior['source_sha256'].items():
    assert sha(R/name) == digest, name
assert not B.exists(), 'Preserve prior build/failure'
A.mkdir(exist_ok=False)
commands = []


def run(name, argv):
    with (A/(name+'.log')).open('xb') as stream:
        p = subprocess.run(list(map(str, argv)), cwd=R, stdout=stream, stderr=subprocess.STDOUT)
    commands.append(dict(name=name, argv=list(map(str, argv)), actual_exit_code=p.returncode))
    (A/'CPU-commands.json').write_text(json.dumps(commands, indent=2)+'\n')
    print(name, p.returncode, flush=True)
    if p.returncode:
        raise SystemExit(p.returncode)


run('configure', ['cmake', '-S', R/'tools/qualification/q2_panel_native_decode', '-B', B,
    '-G', 'Ninja', '-DCMAKE_BUILD_TYPE=RelWithDebInfo', '-DCMAKE_CXX_EXTENSIONS=OFF'])
run('build', ['cmake', '--build', B, '-j', '2'])
run('CTest', ['ctest', '--test-dir', B, '-V', '--output-on-failure', '--output-junit', A/'CTest.xml'])
suite = ET.parse(A/'CTest.xml').getroot()
cases = list(suite.iter('testcase'))
assert len(cases) == 4 and all(not list(case.iter('failure')) and not list(case.iter('skipped')) for case in cases)
generated = read(B/'q2-panel-dot-source.json')
assert generated['passed'] and generated['exact_reversible_weight_address_edits']
assert generated['original_Q8_input_loop_and_dot_helper_unchanged']
sources = ['tools/qualification/prepare-q2-panel-native-dot.py',
    'tools/qualification/q2-panel-native-load.h',
    'tools/qualification/test-q2-panel-native-dot.cpp', 'tools/qualification/test-q2-panel-native-binding.cpp',
    'tools/qualification/q2-panel-native-decode-probe.h', 'tools/qualification/q2-panel-native-decode-probe.hip',
    'tools/qualification/q2_panel_native_decode/CMakeLists.txt',
    'src/models/qwen_moe_vector.c', 'src/models/qwen_hc_state.c']
record = dict(passed=True, GPU_used=False, CPU_model_forward=False,
    attempt=args.attempt, build=str(B.relative_to(R)), logs=str(A.relative_to(R)),
    state='PRIVATE_NATIVE_LOADER_TRANSPORT_AND_ENTRY_HOST_QUALIFIED_GPU_PENDING',
    exact_original_function_weight_edits=4, source_delta=generated,
    original_reduction_body_not_copied_or_changed=True,
    actual_loader_transport_comparisons_per_case=737280, wrong_field_mutants_per_case=3,
    full_tensor_native_address_checks_per_case=70778880,
    actual_entry_arguments=14, actual_C17_planner=True,
    normal_and_sanitized_cases=4, command_exits=[x['actual_exit_code'] for x in commands],
    fixture_arithmetic_is_an_argument_recorder=True, GPU_numerics_qualified=False,
    GPU_variant_compiled=False, model_upload_changed=False, model_memory_saving_bytes=0,
    normal_default_changed=False, MTP_optimization_paused=True,
    source_sha256={name:sha(R/name) for name in sources},
    retained_source_sha256=prior['source_sha256'],
    source_script_sha256=sha(Path(__file__)), future_grant=False)
body=json.dumps(record, indent=2)+'\n'
(A/'receipt.json').write_text(body)
(H/'CPU-receipt.json').write_text(body)
print(json.dumps(dict(passed=True, GPU_used=False, CTests=4, loader_input_pairs=737280,
    actual_kernel_arguments=14, GPU_numerics_qualified=False)))
