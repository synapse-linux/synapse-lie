# SPDX-License-Identifier: MIT
"""Independently re-read source, build commands and actual numerical machine code."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def check(root):
    p = json.loads((root / 'plan.json').read_bytes())
    assert p['GPU_masked'] and not p['model_inference']
    status = json.loads((root / 'build-case-result.json').read_bytes())
    assert status['actual_exit_code'] == 0 and status['timed_out'] is False
    w = root / 'workspace'
    inventory = json.loads((root / 'workspace-inputs.json').read_bytes())
    for name, pin in inventory.items():
        assert (w / name).stat().st_size == pin['bytes'] and sha(w / name) == pin['sha256'], name
    receipt = json.loads((w / 'build-receipt.json').read_bytes())
    assert receipt['passed'] and receipt['numerical_translation_units_compiled'] == 1
    assert not receipt['native_control_recompiled'] and not receipt['host_fixture_recompiled']
    assert not receipt['GPU_used'] and not receipt['actual_GPU_numerics'] and not receipt['actual_operator_timing']
    commands = json.loads((w / 'commands.json').read_bytes())
    assert len(commands) == 3 and all(row['actual_exit_code'] == 0 for row in commands)
    assert commands[0]['argv'][0] == '/opt/rocm/llvm/bin/clang++' and commands[0]['argv'][-4:] == ['-c', str(w / 'probe.hip'), '-o', str(w / 'candidate.o')]
    assert '-fno-associative-math' in commands[0]['argv']
    assert commands[1]['argv'][0] == '/usr/bin/c++' and '-c' not in commands[1]['argv']
    assert commands[2]['argv'] == [str(w / 'fixture'), '--build-info']
    assert sha(w / 'fixture') == receipt['binary']['sha256'] and sha(w / 'candidate.o') == receipt['candidate_object']['sha256']
    spec = importlib.util.spec_from_file_location('independent_ordered_chain_audit', w / 'audit-ordered.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    audit = module.audit(w, root / 'independent-numerical-images')
    for kind in ('normal', 'witness'):
        assert audit['functions'][kind]['code_sha256'] == receipt['static_audit']['functions'][kind]['code_sha256']
        assert audit['functions'][kind]['full_metadata'] == receipt['static_audit']['functions'][kind]['full_metadata']
    return dict(passed=True, plan_sha256=sha(root / 'plan.json'), GPU_used=False,
                model_inference=False, original_inputs_verified=len(inventory),
                single_private_numerical_compile=True, native_control_unchanged=True,
                complete_binary_and_ISA_reverified=True, separate_chain_rounding_present=True,
                functions=audit['functions'], candidate_image_sha256=audit['candidate_image_sha256'],
                actual_GPU_numerics=False, performance_assessed=False, future_grant=False)


root = Path(sys.argv[1])
result = dict(passed=False, plan_sha256=sha(root / 'plan.json'), GPU_used=False, model_inference=False)
try:
    result.update(check(root))
except BaseException as error:
    result.update(error=repr(error), traceback=traceback.format_exc())
(root / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=result['passed'], error=result.get('error'))), flush=True)
raise SystemExit(0 if result['passed'] else 1)
