# SPDX-License-Identifier: MIT
"""Independently qualify saved build outputs; retain frozen review1 unchanged."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

H = Path(__file__).resolve().parent
R = H.parents[2]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())
p = read(H / 'masked-build-plan.json')
r = H / p['label']
w = r / 'workspace'
v = read(H / 'verification.json')
assert not v['passed'] and v['external_passed'] and read(H / 'external-check.json')['passed']
assert read(H / 'actual-masked-build-driver-result.json')['actual_child_exit_code'] == 1
strong = read(r / 'strong-closure.json')
assert strong['commands'] == [dict(role='build', actual_exit_code=0), dict(role='review', actual_exit_code=1)]
failure = read(r / 'independent-review.json')
assert not failure['passed'] and failure['error'] == "AssertionError('resources')"


def inventory():
    for name, digest in strong['artifact_hashes'].items():
        assert sha(r / name) == digest, name


inventory()
b = read(w / 'build-receipt.json')
assert b['passed'] and b['actual_CTests'] == 10
assert not b['GPU_used'] and not b['numerical_GPU_qualified']
suites = {'numerical-CTest': {'hc-down-unroll4-entry-normal', 'hc-down-unroll4-entry-sanitized',
    'hc-down-unroll4-composition', 'hc-down-unroll4-audit-controls'},
    'qualifier-CTest': {'hc-down-unroll4-graph-normal', 'hc-down-unroll4-graph-sanitized',
    'hc-down-unroll4-origin-normal', 'hc-down-unroll4-origin-sanitized',
    'hc-down-unroll4-fixture-composition', 'hc-down-unroll4-real-reader'}}
for name, expected in suites.items():
    rows = ET.parse(w / (name + '.xml')).getroot().findall('testcase')
    assert len(rows) == len(expected) and {x.attrib['name'] for x in rows} == expected
    assert all(x.get('status', 'run') == 'run' and not any(x.find(t) is not None
        for t in ('failure', 'error', 'skipped')) for x in rows)
a = read(r / 'independent-numerical-images/audit.json')
e = b['static_audit']
assert a['passed'] and e['passed']
for key in ('passed', 'native_full_function_metadata_descriptor_exact', 'pair',
            'reference_image_sha256', 'function_symbols'):
    assert a[key] == e[key], key
assert a['image']['sha256'] == e['image']['sha256'] == sha(r / 'independent-numerical-images/images/co00.hsaco')
sys.path.insert(0, str(R / 'tools/qualification'))
from amdgpu_function_isa import count_function, function_extent
from hip_codeobjects import verify_expected_codeobjects
normalized = {}
for role in ('parent', 'candidate'):
    left = dict(a['resources'][role])
    right = dict(e['resources'][role])
    actual_text = (r / ('independent-numerical-images/' + role + '-ISA.txt')).read_bytes()
    expected_text = (w / ('numerical-images/' + role + '-ISA.txt')).read_bytes()
    assert hashlib.sha256(actual_text).hexdigest() == left.pop('disassembly_sha256')
    assert hashlib.sha256(expected_text).hexdigest() == right.pop('disassembly_sha256')
    assert left == right  # Every metadata, descriptor and encoded instruction field.
    old_path = a['image']['path'].encode()
    new_path = e['image']['path'].encode()
    assert actual_text.count(old_path) == expected_text.count(new_path) == 1
    fixed = actual_text.replace(old_path, new_path)
    assert fixed == expected_text  # Only one diagnostic pathname differs.
    image = r / 'independent-numerical-images/images/co00.hsaco'
    symbol = a['function_symbols'][role]
    assert count_function(image, symbol, actual_text.decode()) == left['ISA']
    if role == 'parent':
        reference = w / b['contract']['reference_image']['path']
        assert function_extent(image, symbol)[2] == function_extent(reference, symbol)[2]
    normalized[role] = dict(exact_after_one_header_path_substitution=True,
        normalized_sha256=hashlib.sha256(fixed).hexdigest(),
        full_function_code_sha256=left['ISA']['code_sha256'],
        native_metadata_and_descriptor_compared=True)
roles = {role: dict(path=str(w / 'expected-hc-pair.hsaco'), symbol=a['function_symbols'][role],
    function_sha256=a['resources'][role]['ISA']['code_sha256']) for role in ('parent', 'candidate')}
binary = w / b['binary']['path']
assert sha(binary) == b['binary']['sha256']
images = verify_expected_codeobjects(binary, H / 'saved-replay-linked-images', roles)
for role in roles:
    for key in ('expected_image_sha256', 'expected_image_bytes', 'reached_symbol', 'function_sha256', 'function_bytes'):
        assert images[role][key] == b['exact_linked_images'][role][key]
assert read(w / 'masked-build-info.stdout') == b['binary']['build_info']
inventory()
out = dict(passed=True, actual_CPU_artifact_review=True, new_GPU_work=False, new_HIP_compile=False,
    original_frozen_review_passed=False, original_review_exit_code=1, failure_preserved=True,
    actual_CTests=10, skipped_CTests=0, artifact_hashes_verified=len(strong['artifact_hashes']),
    all_artifacts_rehashed_before_and_after=True, complete_function_metadata_descriptor_exact=True,
    disassembly_header_reconciliation=normalized, complete_linked_images_reverified=True,
    numerical_GPU_qualified=False, operator_performance_assessed=False,
    normal_default_changed=False, binary=b['binary'], source_sha256=sha(Path(__file__)),
    plan_sha256=sha(H / 'masked-build-plan.json'), strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'], future_grant=False)
(H / 'corrected-saved-CPU-artifact-review.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, actual_CTests=10, preserved_review_exit=1,
    new_GPU_work=False, native_control_exact=True)))
