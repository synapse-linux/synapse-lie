# SPDX-License-Identifier: MIT
"""Reconcile saved native-machine tests, source custody and priced trace rows."""
import ast
import base64
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
E = H.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
result = json.loads((H/'final/result.json').read_bytes())
thermal = json.loads((H/'final-thermal/result.json').read_bytes())
priced = json.loads((H/'priced-saved-Q8.json').read_bytes())
assert result['passed'] and not result['GPU_used'] and result['negative_control_count'] == 61
assert thermal['exit_code'] == thermal['child_exit_code'] == 0 and thermal['reason'] is None
assert priced['passed'] and len(priced['negative_controls']) == 11
for name,digest in result['source_sha256'].items():
    assert sha(Path('tools/qualification')/name) == digest
for p,digest in result['tool_sha256'].items():assert sha(p) == digest
for row in result['commands']:
    assert row['actual_exit_code'] == 0
    kind = 'native-notes' if '--notes' in row['argv'] else 'native-ISA'
    assert sha(H/'final'/(kind+'.stdout')) == row['stdout_sha256']
assert result['real_selected_image_sha256'] == 'd7240da676142ef6ad7013ebf63a1e45e8acc52bf89f8d4f0dea6b735f017f3c'
assert result['real_selected_function']['code_sha256'] == 'ceebbfbd80a04fcbc8d9d3ee1c90d21a179e91d2c38c0ef10380600bbed27f8f'
assert not result['actual_candidate_audited'] and not result['actual_candidate_resources_measured']
for p,digest in priced['source_sha256'].items():assert sha(p) == digest
pins_path = E/'r852-q8-weight-hint-selected-control/source-pins-after-check.json'
pins = json.loads(pins_path.read_bytes())
for p,record in pins['sources'].items():
    assert Path(p).stat().st_size == record['bytes'] and sha(p) == record['sha256']
spec = importlib.util.spec_from_file_location('weight_composer',Path('tools/qualification/q8-weight-cache-hint-compose.py'))
composer = importlib.util.module_from_spec(spec);spec.loader.exec_module(composer)
body,composition = composer.compose(Path('kernels/hip/qwen_flash/q8_k_cooperative_body.inc').read_bytes())
assert hashlib.sha256(body).hexdigest() == '4bc0c57cfb9389b5436641b433d839f56a7f966f3038145dbf756ef0470092dc'
assert composition['inverse_exact'] and composition['edits'] == 2
cmake_path = Path('tools/qualification/q8_weight_cache_hint/CMakeLists.txt')
before = subprocess.run(['git','show','525639a18:'+str(cmake_path)],capture_output=True,check=False)
assert before.returncode == 0
after = cmake_path.read_bytes()
assert before.stdout[before.stdout.index(b'include(CTest)'):] == after[after.index(b'include(CTest)'):]
assert b'add_dependencies(q8_weight_hint_numeric q8_weight_control_numeric)' in after
assert b'add_custom_target(q8_weight_hint_machine_audit ALL DEPENDS' in after
assert result['real_selected_image_sha256'].encode() in after
for p in ('tools/qualification/q8-weight-cache-hint-audit.py',
          'tools/qualification/test-q8-weight-cache-hint-audit.py',str(Path(__file__))):ast.parse(Path(p).read_bytes())
raw = []
for p in [H/'final/native-notes.stdout',H/'final/native-ISA.stdout']:
    b = p.read_bytes();raw.append(dict(path=str(p.relative_to(H)),bytes=len(b),sha256=sha(p),base64=base64.b64encode(b).decode()))
with(H/'native-machine-output-bytes.json').open('x')as f:json.dump(dict(files=raw),f,indent=2);f.write('\n')
out = dict(passed=True,CPU_only=True,new_GPU_scope=False,numerical_source_unchanged=True,
    R852_qualifier_source_pins_unchanged=True,source_composition=composition,
    actual_saved_native_complete_function_checked=True,real_native_function_bytes=1032,
    real_native_instruction_packets=175,real_native_used_VGPR=36,real_native_reserved_VGPR=40,
    actual_machine_auditor_negative_controls=61,cost_record_negative_controls=11,
    model_matrix_groups=priced['count_by_m'],observed_calls_by_m=priced['observed_calls_by_m'],
    priced_stages=priced['priced_stages'],unchanged_six_declared_CPU_CTest_recipes=True,
    actual_CMake_CTest_or_HIP_build_run=False,actual_candidate_machine_code_checked=False,
    source_and_recipe_preparation_only=True,actual_GPU_numerical_or_speed_result=False,
    physical_bandwidth_or_occupancy_measured=False,normal_default_changed=False,
    source_sha256={str(p):sha(p) for p in [cmake_path,Path(__file__),Path('tools/qualification/q8-weight-cache-hint-audit.py'),
        Path('tools/qualification/test-q8-weight-cache-hint-audit.py'),pins_path]},
    evidence_sha256={str(p.relative_to(H)):sha(p)for p in [H/'final/result.json',H/'final-thermal/result.json',
        H/'priced-saved-Q8.json',H/'native-machine-output-bytes.json']},future_grant=False)
with(H/'review.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out,indent=2))
