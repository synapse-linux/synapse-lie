# SPDX-License-Identifier: MIT
"""Reconcile the source-only correction without claiming a new GPU build."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    spec = importlib.util.spec_from_file_location('current_Q8_model_composer', R / 'tools/qualification/q8-generic-cu-model-compose.py')
    composer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(composer)
    parent = H.parent / ('r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/'
        'workspace/canonical-executor.cpp')
    header = parent.parent / 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.hpp'
    cpp, proof = composer.compose(parent.read_bytes())
    hpp, header_proof = composer.compose_header(header.read_bytes())
    assert proof['inverse_exact'] and header_proof['inverse_exact']
    original = read(H.parent / 'r817-q8-selective-model256k/analysis.json')
    assert original['failure_evidence_verified'] and original['external_retirement_passed']
    assert original['candidate_actual_CU_calls'] == 0 and not original['warmup_or_ABBA_started']
    modes = {}
    for mode in ('normal', 'sanitized'):
        value = read(H / ('seams-' + mode + '/verification.json'))
        thermal = read(H / ('seams-' + mode + '-thermal/result.json'))
        assert value['passed'] and value['CPU_only'] and value['numerical_leaf_mocked']
        assert value['actual_caller_expressions'] and not value['model_inference'] and not value['GPU_used']
        # The later composition-CLI change does not change generated caller or
        # header bytes; compare those complete bytes' digests, not filename.
        assert value['composed_source_sha256'] == hashlib.sha256(cpp).hexdigest()
        assert value['composed_header_sha256'] == hashlib.sha256(hpp).hexdigest()
        assert thermal['exit_code'] == thermal['child_exit_code'] == 0 and thermal['reason'] is None
        assert max(thermal['peak_c'].values()) < 98
        assert len(value['commands']) == 5
        assert [x['actual_exit_code'] for x in value['commands']] == [7, 0, 1, 1, 1]
        assert [x['counters']['missing_or_wrong_forwarded_flags'] for x in value['commands']] == [6, 0, 1, 1, 1]
        for command in value['commands']:
            assert command['compiler_exit'] == 0 and command['counters']['CPU_call_expression_cases'] == 96
        modes[mode] = dict(passed=True, actual_compiles=5, actual_programs=5,
                           leak_detection=(mode == 'sanitized'), verification_sha256=sha(H / ('seams-' + mode + '/verification.json')))
    final = read(H / 'final-composition-r2-thermal/result.json')
    assert final['exit_code'] == final['child_exit_code'] == 0 and final['reason'] is None
    log = (H / 'final-composition-r2-thermal/command.log').read_text()
    assert 'Ran 9 tests' in log and 'OK' in log
    failure = read(H / 'final-composition-thermal/result.json')
    assert failure['exit_code'] == failure['child_exit_code'] == 1
    assert 'NameError' in (H / 'final-composition-thermal/command.log').read_text()
    sources = ['tools/qualification/q8-generic-cu-model-compose.py',
               'tools/qualification/test-q8-generic-cu-model-compose.py',
               'tools/qualification/check-q8-generic-cu-semantic-seams.py',
               'tools/qualification/q8-generic-cu-model-build.py',
               'tools/qualification/q8_generic_cu_model/CMakeLists.txt']
    for name in sources:
        if name.endswith('.py'):
            ast.parse((R / name).read_bytes(), filename=name)
    out = dict(schema='lie.q8-ordinary-caller-propagation.v1', passed=True,
        source_composition=proof, header_composition=header_proof,
        actual_local_unit_tests=9, source_expression_controls=modes,
        actual_source_expression_compiles=10, actual_source_expression_programs=10,
        retained_local_unit_fixture_failure=dict(exit_code=1, failure='test variable scope NameError', corrected_final_exit_code=0),
        numeric_leaves_mocked=True, CPU_model_forward=False, GPU_used=False,
        complete_model_compilation_verified=False, new_remote_CTests_executed=0,
        next_masked_build_expected_CTests=12, model_launch_verified=False,
        model_performance_measured=False, normal_artifact_promoted=False,
        numerical_GPU_source_changed=False, MTP_optimization_paused=True,
        source_sha256={n: sha(R / n) for n in sources},
        predecessor_label=original['label'], predecessor_strong_sha256=original['strong_sha256'],
        predecessor_release_sha256=original['release_sha256'],
        next_action='Fresh masked matched model build including CPP/header composition and12actual CTests,then a separately frozen original-model diagnostic/warmup/ABBA comparison.',
        future_grant=False)
    (H / 'analysis.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k not in ('source_composition', 'header_composition', 'source_expression_controls', 'source_sha256')}))


if __name__ == '__main__':
    main()
