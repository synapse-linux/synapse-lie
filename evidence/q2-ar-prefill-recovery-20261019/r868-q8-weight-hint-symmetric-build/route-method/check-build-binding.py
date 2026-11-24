# SPDX-License-Identifier: MIT
"""CPU contract controls, using the saved actual R863 receipt as a negative."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
spec = importlib.util.spec_from_file_location('build_binding', HERE / 'bind-build.py')
binding = importlib.util.module_from_spec(spec)
spec.loader.exec_module(binding)
read, sha = binding.read, binding.sha
old = HERE.parents[1] / 'r863-q8-weight-hint-model-build'
prior = read(old / 'masked-build-plan.json')
root = old / prior['label']
raw_proof = root / 'workspace/build/build-receipt.json'
actual_old = read(raw_proof)
tests = (root / 'workspace/build/tests.xml').read_bytes()
contract = read(HERE.parent / 'contract.json')
refused = []


def reject(name, proof, xml=tests):
    try:
        binding.proof_contract(proof, contract, xml)
    except (AssertionError, KeyError):
        refused.append(name)
    else:
        raise AssertionError('Invalid binding accepted: ' + name)


reject('actual_saved_R863_outer_owner_link', actual_old)
# This positive is explicitly modeled receipt data, never an actual R868 link.
fixture = copy.deepcopy(actual_old)
fixture.update(actual_C17_units=10, symmetric_real_owner_path=True,
               numerical_leaf_wrap=binding.LEAF, current_HTTP_context_fix_preserved=True,
               HTTP_response_object=contract['qualified_HTTP_response_object'],
               source_sha256=contract['source_sha256'])
for row in fixture['link_commands'].values():
    row['argv'] = [a.replace('--wrap=lie_hip_qwen_q8_vector_k_cooperative_automatic',
                             '--wrap=' + binding.LEAF) for a in row['argv']]
binding.proof_contract(fixture, contract, tests)

for field, value in [('actual_C17_units', 8), ('actual_CTests', 30),
                     ('current_HTTP_context_fix_preserved', False),
                     ('symmetric_real_owner_path', False), ('GPU_used', True),
                     ('actual_model_selection_verified', True), ('future_grant', True),
                     ('candidate_object_sha256', '0' * 64)]:
    item = copy.deepcopy(fixture)
    item[field] = value
    reject('invalid_' + field, item)
item = copy.deepcopy(fixture)
item['HTTP_response_object']['sha256'] = '0' * 64
reject('wrong_HTTP_object', item)
item = copy.deepcopy(fixture)
item['link_commands']['captured']['argv'] = [
    a.replace('--wrap=' + binding.LEAF,
              '--wrap=lie_hip_qwen_q8_vector_k_cooperative_automatic')
    for a in item['link_commands']['captured']['argv']]
reject('captured_keeps_outer_owner_wrap', item)
item = copy.deepcopy(fixture)
item['binaries']['captured']['images']['sha256_counts'].pop(contract['candidate_image_sha256'])
reject('captured_missing_hint_image', item)
item = copy.deepcopy(fixture)
next(c for c in item['commands'] if c['name'] == 'metadata-captured')['actual_exit_code'] = 7
reject('failed_actual_metadata_command', item)
item = copy.deepcopy(fixture)
next(c for c in item['commands'] if c['name'] == 'metadata-captured')['argv'][1:] = ['--help']
reject('wrong_actual_metadata_command', item)
for kind in ['skipped', 'failure', 'error']:
    xml = ET.fromstring(tests)
    ET.SubElement(xml.findall('.//testcase')[0], kind)
    reject('CTest_' + kind, fixture, ET.tostring(xml))
xml = ET.fromstring(tests)
rows = xml.findall('.//testcase')
rows[1].set('name', rows[0].get('name'))
reject('duplicate_CTest_name', fixture, ET.tostring(xml))
assert not (HERE.parent / 'masked-build-plan.json').exists()
try:
    binding.intake()
except FileNotFoundError as error:
    assert error.filename == str(HERE.parent / 'masked-build-plan.json')
else:
    raise AssertionError('Unbuilt R868 accepted')
assert not (HERE / 'actual-build-binding.json').exists()
imports = [n for n in ast.walk(ast.parse((HERE / 'bind-build.py').read_bytes()))
           if isinstance(n, (ast.Import, ast.ImportFrom))]
assert not any((getattr(n, 'module', '') or '').startswith(('subprocess', 'socket', 'urllib')) or
               any(a.name.startswith(('subprocess', 'socket', 'urllib')) for a in n.names) for n in imports)
result = dict(passed=True, CPU_only=True, remote_calls=0, GPU_used=False,
              modeled_positive_receipt_only=True, actual_new_link_verified=False,
              actual_new_model_route_verified=False, performance_assessed=False,
              actual_saved_old_link_refused=True, unbuilt_R868_refused_before_network=True,
              refused_controls=refused, actual_source_receipt_sha256=sha(raw_proof),
              actual_source_tests_sha256=hashlib.sha256(tests).hexdigest(),
              source_sha256={p.name: sha(p) for p in [Path(__file__), HERE / 'bind-build.py']},
              future_grant=False)
with (HERE / 'build-binding-method-checks.json').open('x') as output:
    json.dump(result, output, indent=2)
    output.write('\n')
print(json.dumps(result))
