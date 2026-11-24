# SPDX-License-Identifier: MIT
"""Replay historical image bytes on CPU; never a new normal/MTP inference."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

H = Path(__file__).resolve().parent
R, E = H.parents[2], H.parent
Q = R / 'tools/qualification'
sys.path.insert(0, str(Q))
spec = importlib.util.spec_from_file_location('normal_Q8_byte_reader', Q / 'q8-weight-hint-normal-images.py')
reader = importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
read = lambda p: json.loads(p.read_bytes())
prior = E / 'r869-q8-weight-hint-symmetric-model-route'
plan = read(prior / 'window-plan.json')
root = prior / plan['label']
verified, strong = read(prior / 'verification.json'), read(root / 'strong-closure.json')
assert sha(root / 'strong-closure.json') == verified['strong_sha256']
assert strong['plan_sha256'] == sha(prior / 'window-plan.json') == sha(root / 'plan.json')
expected = {}
for role, name in [('native', 'cu'), ('hint', 'hint')]:
    path = R / plan['local_inputs']['expected-' + name + '.hsaco']
    assert sha(path) == plan['expected_images'][name]['sha256']
    expected[role] = path.read_bytes()
assert reader.digest(expected['native']) == reader.NATIVE_CU_IMAGE
_, size, body = reader.function_extent(R / plan['local_inputs']['expected-hint.hsaco'], reader.HINT_SYMBOL)
assert size == 1032 and reader.digest(body) == reader.HINT_FUNCTION
records = []
for index, case in enumerate(plan['case_specs']):
    directory = root / (str(index) + '-' + case['name'] + '-images')
    pins = {}
    for name in ('loaded-codeobjects.json', 'expected-parent.hsaco', 'expected-candidate.hsaco',
                 'loaded-parent-storage.hsaco', 'loaded-candidate-storage.hsaco'):
        path = directory / name;key = str(path.relative_to(root))
        assert sha(path) == strong['artifact_hashes'][key]
        pins[name] = sha(path)
    # Both historical AR arms loaded both modules, including the unused hint
    # in the native control. Preserve that frozen role map; loading does not
    # prove dispatch, and neither AR capture is an MTP exclusion witness.
    assert case['loaded_roles'] == {'parent': 'cu', 'candidate': 'hint'}
    proof = reader.loaded_images(directory, expected, mtp=False)
    records.append(dict(original_case=case['name'], original_model_mode='ordinary-ar',
        tested_byte_mapping='native-and-hint-in-both-original-AR-arms',
        actual_MTP_inference_verified=False, capture_file_sha256=pins, proof=proof))
guard = read(H / 'initial-thermal/result.json')
assert guard['exit_code'] == guard['child_exit_code'] == 0
assert 'Ran 7 tests' in (H / 'initial-thermal/command.log').read_text()
pins = read(H / 'initial-source-inputs.json')
for name, pin in pins.items(): assert sha(R / name) == pin
result = dict(passed=True, actual_CPU_unittest_cases=7, saved_hsa_capture_replays=2,
    original_qualified_function_bytes=1032, original_qualified_function_sha256=reader.HINT_FUNCTION,
    new_normal_artifact_checked=False, new_normal_model_GPU_run=False, actual_MTP_inference_verified=False,
    capture_origin_reused_from_original_qualified_scope=True, GPU_used=False,
    performance_assessed=False, quality_assessed=False, normal_artifact_promoted=False,
    source_sha256={**pins, str(Path(__file__).resolve().relative_to(R)): sha(Path(__file__).resolve())},
    original_scope_plan_sha256=sha(prior / 'window-plan.json'),
    original_scope_strong_sha256=sha(root / 'strong-closure.json'),
    saved_replays=records, future_grant=False)
(H / 'method-qualification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k not in ('saved_replays', 'source_sha256')}, indent=2))
