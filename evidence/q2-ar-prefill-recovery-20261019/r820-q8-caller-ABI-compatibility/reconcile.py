# SPDX-License-Identifier: MIT
"""Record source/ABI-only controls; do not claim a complete model build."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    spec = importlib.util.spec_from_file_location('compatible_composer', R / 'tools/qualification/q8-generic-cu-model-compose.py')
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    parent = H.parent / ('r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/'
        'workspace/canonical-executor.cpp')
    cpp, composition = model.compose(parent.read_bytes())
    hpp, header = model.compose_header((parent.parent / 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.hpp').read_bytes())
    assert composition['legacy_helper_signatures_preserved'] and not composition['numerical_bodies_duplicated']
    assert header['legacy_helper_declarations_preserved'] and header['legacy_helper_wrappers_default_false']
    assert composition['inverse_exact'] and header['inverse_exact']
    modes = {}
    for mode in ('normal', 'sanitized'):
        seams = read(H / ('seams-' + mode + '/verification.json'))
        abi_dir = 'ABI-normal-r2' if mode == 'normal' else 'ABI-sanitized'
        abi = read(H / abi_dir / 'verification.json')
        for value in (seams, abi):
            assert value['passed'] and value['CPU_only'] and not value['GPU_used'] and not value['model_inference']
            assert value['composed_source_sha256'] == hashlib.sha256(cpp).hexdigest()
            assert value['composed_header_sha256'] == hashlib.sha256(hpp).hexdigest()
        assert len(seams['commands']) == 6
        assert [v['actual_exit_code'] for v in seams['commands']] == [7, 0, 1, 1, 1, 0]
        assert [v['counters']['missing_or_wrong_forwarded_flags'] for v in seams['commands']] == [6, 0, 1, 1, 1, 0]
        assert all(v['counters']['CPU_call_expression_cases'] == 96 for v in seams['commands'][:5])
        assert seams['commands'][-1]['counters']['CPU_call_expression_cases'] == 48
        assert abi['missing_legacy_link_refused'] and abi['retained_header_consumer_link_verified']
        assert len(abi['original_helper_symbols']) == len(abi['actual_R819_missing_symbols_refused']) == 3
        assert abi['original_helper_symbols'] == abi['actual_R819_missing_symbols_refused']
        assert [v['actual_exit_code'] for v in abi['commands']] == [0, 0, 0, 1, 0, 0]
        assert abi['sanitized'] is (mode == 'sanitized')
        modes[mode] = dict(passed=True, source_expression_programs=6,
            semantic_cases_per_nonlegacy_program=96, legacy_default_false_cases=48,
            real_old_helper_symbols_verified=3, actual_R819_executor_rejected=True,
            retained_signature_consumer_link_and_run=True, numerical_leaves_mocked=True,
            seams_sha256=sha(H / ('seams-' + mode + '/verification.json')),
            ABI_sha256=sha(H / abi_dir / 'verification.json'))
    unit = read(H / 'composition-thermal/result.json')
    assert unit['exit_code'] == unit['child_exit_code'] == 0 and unit['reason'] is None
    assert 'Ran 10 tests' in (H / 'composition-thermal/command.log').read_text()
    failed = read(H / 'ABI-normal-thermal/result.json')
    assert failed['exit_code'] == failed['child_exit_code'] == 1
    old_build = read(H.parent / 'r819-q8-semantic-model-build/analysis.json')
    assert old_build['failure_evidence_verified'] and old_build['external_retirement_passed']
    source_names = ['tools/qualification/q8-generic-cu-model-compose.py',
        'tools/qualification/test-q8-generic-cu-model-compose.py',
        'tools/qualification/check-q8-generic-cu-semantic-seams.py',
        'tools/qualification/check-q8-generic-cu-ABI.py',
        'tools/qualification/q8-generic-cu-model-build.py',
        'tools/qualification/q8_generic_cu_model/CMakeLists.txt']
    for n in source_names:
        if n.endswith('.py'): ast.parse((R / n).read_bytes(), filename=n)
    out = dict(schema='lie.q8-caller-ABI-compatibility-source.v1', passed=True,
        composition=composition, header_composition=header, modes=modes,
        actual_local_unit_tests=10, source_expression_programs=12,
        actual_retained_signature_consumer_programs=2, numerical_leaves_mocked=True,
        initial_local_checker_failure='Mangled-name substring comparison; exact ELF-key sets now required; original exit1 retained.',
        full_model_compilation_verified=False, actual_model_launch_verified=False,
        GPU_used=False, CPU_model_forward=False, model_performance_measured=False,
        normal_artifact_promoted=False, numerical_GPU_source_changed=False,
        next_masked_build_expected_CTests=13, new_remote_CTests_executed=0,
        source_sha256={n: sha(R / n) for n in source_names},
        predecessor_label=old_build['label'], predecessor_strong_sha256=old_build['strong_sha256'],
        predecessor_release_sha256=old_build['release_sha256'],
        next_action='Fresh masked matched model build;all original strong Executor symbols must survive before archive/client link;13CTest/full source-header-member-image review,then a separate actual model gate.',
        future_grant=False)
    (H / 'analysis.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k not in ('composition', 'header_composition', 'modes', 'source_sha256')}))


if __name__ == '__main__':
    main()
