# SPDX-License-Identifier: MIT
"""Independent masked client/image and machine-readable CTest verification."""
import hashlib
import json
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def check(root):
    workspace = root / 'workspace'
    plan = json.loads((root / 'plan.json').read_text())
    assert plan['GPU_masked'] and not plan['model_inference']
    status = json.loads((root / 'build-case-result.json').read_text())
    assert status['actual_exit_code'] == 0 and not status['timed_out']
    inventory = json.loads((root / 'workspace-inputs.json').read_text())
    for name, pin in inventory.items():
        assert (workspace / name).stat().st_size == pin['bytes'] and sha(workspace / name) == pin['sha256'], name
    receipt = json.loads((workspace / 'build-receipt.json').read_text())
    assert receipt['passed'] and receipt['actual_CTests'] == 5
    assert receipt['numerical_translation_units_compiled'] == 1 and receipt['candidate_recompiled']
    commands = json.loads((workspace / 'commands.json').read_text())
    assert len(commands) == 3 and all(row['actual_exit_code'] == 0 for row in commands)
    assert commands[2]['argv'] == ['/usr/bin/ctest', '--test-dir', str(workspace / 'build'),
        '--output-on-failure', '--output-junit', str(workspace / 'ctest.xml')]
    xml = ET.parse(workspace / 'ctest.xml').getroot()
    cases = xml.findall('testcase')
    assert len(cases) == 5 and {case.attrib['name'] for case in cases} == {
        'q8-subwave-reader', 'q8-original-array-reader', 'q8-subwave-client-CLI',
        'q8-subwave-graph-normal', 'q8-subwave-graph-sanitized'}
    assert not any(case.find(tag) is not None for case in cases for tag in ('failure', 'error', 'skipped'))
    assert all(case.get('status', 'run') == 'run' for case in cases)
    binary = workspace / receipt['binary']['path']
    assert sha(binary) == receipt['binary']['sha256']
    sys.path.insert(0, str(workspace / 'tools/qualification'))
    from hip_codeobjects import verify_expected_codeobjects
    contract = receipt['contract']
    roles = {role: dict(path=str(workspace / ('expected-' + role + '.hsaco')),
        symbol=contract['symbols']['native' if role == 'parent' else 'candidate'],
        function_sha256=contract['images'][role]['function_sha256']) for role in ('parent', 'candidate')}
    actual = verify_expected_codeobjects(binary, root / 'independent-linked-images', roles)
    # Extraction output directories differ; compare all artifact/role facts.
    for role in roles:
        for key in ('expected_image_sha256', 'expected_image_bytes', 'reached_symbol', 'function_sha256', 'function_bytes'):
            assert actual[role][key] == receipt['exact_linked_images'][role][key]
    import importlib.util
    spec = importlib.util.spec_from_file_location('independent_candidate_audit', workspace / 'audit-object.py')
    auditor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(auditor)
    audit = auditor.audit(workspace, root / 'independent-numerical-images')
    assert audit == receipt['corrected_static_audit']
    candidate_image = audit['objects']['candidate']['image_sha256']
    assert candidate_image != contract['old_failed_candidate_image_sha256']
    assert receipt['candidate_source_materializes_both_final_partials']
    return dict(passed=True, plan_sha256=sha(root / 'plan.json'), GPU_used=False,
        model_inference=False, actual_CTests=5, original_inputs_verified=len(inventory),
        numerical_objects_recompiled=True, actual_complete_images_reverified=True,
        binary=receipt['binary'], graph_symbols=contract['symbols'],
        actual_GPU_numerics=False, performance_assessed=False, future_grant=False)


root = Path(sys.argv[1])
result = dict(passed=False, GPU_used=False, plan_sha256=sha(root / 'plan.json'))
try:
    result.update(check(root))
except BaseException as error:
    result.update(error=repr(error), traceback=traceback.format_exc())
(root / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=result['passed'], error=result.get('error'))))
raise SystemExit(0 if result['passed'] else 1)
