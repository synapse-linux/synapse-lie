# SPDX-License-Identifier: MIT
"""Independent canonical-source,26-CTest,normal link and complete-image review."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())


def check(root):
    W = root / 'workspace'
    p = read(root / 'plan.json')
    status = read(root / 'build-case-result.json')
    assert p['GPU_masked'] and status['actual_exit_code'] == 0 and not status['timed_out']
    for name, pin in read(root / 'workspace-inputs.json').items():
        assert (W / name).stat().st_size == pin['bytes'] and sha(W / name) == pin['sha256'], name
    c, r = read(W / 'contract.json'), read(W / 'build-receipt.json')
    assert r['passed'] and r['actual_CTests'] == 26 and r['numerical_TUs_compiled'] == 1
    assert not r['native_numerical_objects_recompiled'] and not r['GPU_used']
    assert r['actual_canonical_provider_source_verified'] and r['explicit_shared_C17_call']
    tests = ET.parse(W / 'CTest.xml').getroot().findall('testcase')
    names = {'q8-cu-normal-actual-key', 'q8-cu-matrix-normal', 'q8-cu-matrix-sanitized',
        'q8-cu-policy', 'q8-cu-caller-ON', 'q8-cu-caller-OFF', 'q8-cu-attention-policy',
        'q8-cu-attention-caller', 'q8-cu-caller-REPLAY', 'q8-cu-caller-GROUPED'} | {f'q8-cu-{mode}-{setting}-{state}'
        for mode in ('normal', 'sanitized') for setting in ('unset', '0', '1', 'invalid')
        for state in ('ready', 'failed')}
    assert len(tests) == 26 and {t.attrib['name'] for t in tests} == names
    assert all(t.get('status', 'run') == 'run' and not any(
        t.find(tag) is not None for tag in ('failure', 'error', 'skipped')) for t in tests)
    assert sha(W / 'canonical-executor.cpp') == c['normal_executor_sha256']
    assert (W / 'canonical-executor.cpp').read_bytes() == (
        W / 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp').read_bytes()
    sys.path.insert(0, str(W / 'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    from amdgpu_function_isa import function_extent
    import yaml
    bound = W / 'build/runtime/lie-q8-cu-mode/q8-cu-mode-bound.o'
    numerical, = extract_codeobjects(bound, root / 'independent-CU-image')
    assert sha(numerical) == r['normal_CU_image_sha256']
    notes = __import__('subprocess').check_output(
        ['/opt/rocm/llvm/bin/llvm-readelf', '--notes', str(numerical)], text=True)
    meta = yaml.safe_load(notes[notes.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']
    assert meta == [c['qualified_CU_metadata']] == [r['normal_CU_metadata']]
    _, size, body = function_extent(numerical, c['candidate_symbol'])
    assert size == c['qualified_CU_function_bytes']
    assert hashlib.sha256(body).hexdigest() == c['qualified_CU_function_sha256'] == r['qualified_CU_function_sha256']
    for role, pin in r['binaries'].items():
        binary = W / pin['path']
        assert sha(binary) == pin['sha256']
        images = extract_codeobjects(binary, root / ('independent-' + role))
        assert Counter(sha(x) for x in images) == Counter(c['parent_image_sha256']) + Counter([sha(numerical)])
        assert b'LIE_DIAG_Q8_CU_MODE\0' not in binary.read_bytes()
        assert not any('--wrap=lie_hip_qwen_q8_vector_k_cooperative' in a
            for a in r['link_commands'][role]['argv'])
    for pin in c['retained_link_inputs']: assert sha(pin['path']) == pin['sha256']
    assert all(row['actual_exit_code'] == 0 for row in read(W / 'commands.json'))
    return dict(passed=True, plan_sha256=sha(root / 'plan.json'), actual_CTests=26,
        canonical_normal_provider_source_verified=True, all38_selected_native_images_exact=True,
        qualified_CU_function_and_metadata_exact=True, shared_normal_three_client_provider=True,
        model_inference=False, GPU_used=False, normal_artifact_promoted=False, future_grant=False)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    result = dict(passed=False, plan_sha256=sha(root / 'plan.json'), GPU_used=False)
    try:
        result.update(check(root))
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    (root / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=result['passed'], error=result.get('error'))))
    raise SystemExit(0 if result['passed'] else 1)
