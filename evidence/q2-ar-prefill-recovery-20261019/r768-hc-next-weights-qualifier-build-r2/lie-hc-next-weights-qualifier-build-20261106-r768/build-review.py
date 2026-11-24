# SPDX-License-Identifier: MIT
"""Independently rehash every input and bind the linked full numerical image."""
import hashlib, importlib.util, json
from pathlib import Path
import sys, traceback

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())


def check(r):
    w = r / 'workspace'
    case, p = read(r / 'build-case-result.json'), read(r / 'plan.json')
    assert case['actual_exit_code'] == 0 and not case['timed_out'] and p['GPU_masked']
    inventory = read(r / 'workspace-inputs.json')
    for name, row in inventory.items():
        assert (w / name).stat().st_size == row['bytes'] and sha(w / name) == row['sha256'], name
    b = read(w / 'build-receipt.json')
    assert b['passed'] and b['inherited_actual_CTests'] == 10 and b['new_CTests_executed'] == 0
    assert b['numerical_translation_units_compiled'] == 0
    assert not any(b[k] for k in ('GPU_used', 'model_inference', 'actual_GPU_numerics',
        'operator_performance_assessed', 'normal_default_changed', 'future_grant'))
    commands = read(w / 'commands.json')
    assert commands == b['commands'] and [x['name'] for x in commands] == ['configure', 'build', 'build-info']
    assert all(x['actual_exit_code'] == 0 for x in commands)
    old = read(w / 'retained/build-receipt.json')
    assert old['passed'] and old['actual_CTests'] == 10 and old['skipped_CTests'] == 0
    assert sha(w / 'retained/build-receipt.json') == b['numerical_build_receipt_sha256']
    assert sha(w / 'retained/candidate.o') == old['object']['sha256']
    binary = w / b['binary']['path']
    assert sha(binary) == b['binary']['sha256']
    assert read(w / 'build-info.stdout') == b['binary']['build_info']
    sys.path.insert(0, str(w / 'tools/qualification'))
    spec = importlib.util.spec_from_file_location('independent_link_audit', w / 'tools/qualification/hc-next-weights-audit.py')
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    a = m.audit(binary, w / 'retained/native.hsaco', sha(w / 'retained/native.hsaco'),
        b['source_contract']['native_function_sha256'], r / 'independent-linked-images',
        '/opt/rocm/llvm/bin/llvm-readelf', '/opt/rocm/llvm/bin/llvm-objdump')
    assert a['image']['sha256'] == b['static_audit']['image']['sha256'] == old['static_audit']['image']['sha256']
    for role in ('parent', 'candidate'):
        for key in ('metadata', 'ISA', 'descriptor_hex', 'disassembly_body_sha256'):
            assert a['resources'][role][key] == b['static_audit']['resources'][role][key]
    return dict(passed=True, GPU_used=False, actual_GPU_numerics=False,
        original_inputs_verified=len(inventory), numerical_translation_units_compiled=0,
        complete_linked_pair_image_exact=True, original_numerical_object_unchanged=True,
        inherited_actual_CTests=10, new_CTests_executed=0, binary=b['binary'],
        model_inference=False, normal_default_changed=False, future_grant=False)


if __name__ == '__main__':
    r = Path(sys.argv[1]); out = dict(passed=False, plan_sha256=sha(r / 'plan.json'), GPU_used=False)
    try: out.update(check(r))
    except BaseException as exc: out.update(error=repr(exc), traceback=traceback.format_exc())
    (r / 'independent-review.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(dict(passed=out['passed'], error=out.get('error'))))
    raise SystemExit(0 if out['passed'] else 1)
