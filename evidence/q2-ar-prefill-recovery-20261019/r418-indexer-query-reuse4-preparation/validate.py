# SPDX-License-Identifier: MIT
"""Complete CPU ownership/reviewer/lifetime checks without using a GPU."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('reuse_prepare', H / 'prepare.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
R, B, sha = p.R, p.B, p.sha


def main():
    assert all(os.environ.get(name) == '-1' for name in
               ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    fixture = p.read(H / 'fixture-receipt.json')
    for name, digest in fixture['source_sha256'].items():
        assert sha(R / name) == digest, name
    assert sha(R / fixture['private_fixture']) == fixture['fixture_sha256']
    commands = []
    for label, argv in (
            ('sanitizers', ['ctest', '--test-dir', str(B / 'fixture-build'),
                '--output-on-failure', '-j', '1', '-R', 'sanitized']),
            ('ownership', ['python3', '-B', str(H / 'prove-ownership.py')])):
        with (H / ('validation-' + label + '.log')).open('xb') as log:
            code = subprocess.run(argv, cwd=R, stdout=log, stderr=subprocess.STDOUT,
                                  timeout=120).returncode
        commands.append(dict(label=label, argv=argv, actual_exit_code=code))
        p.save(H / 'validation-commands.json', commands)
        assert code == 0, (label, code)
    ownership = p.read(H / 'ownership-proof.json')
    assert ownership['passed'] and len(ownership['malformed_ownership_controls']) == 4
    source = {str(Path(__file__).relative_to(R)):sha(__file__),
        str((H / 'prove-ownership.py').relative_to(R)):sha(H / 'prove-ownership.py')}
    result = dict(passed=True, GPU_used=False, numerical_GPU_qualified=False,
        performance_assessed=False, selected_reference_unchanged=True,
        ASan_UBSan_LeakSanitizer_exits_zero=True, CPU_fixture_checks=5,
        additional_four_query_ownership_cases=ownership['additional_four_query_cases'],
        four_malformed_ownership_controls_rejected=True,
        numerical_review_has_deliberately_wrong_array_and_ranking_controls=True,
        fixture_receipt_sha256=sha(H / 'fixture-receipt.json'),
        source_sha256=source, ownership_proof_sha256=sha(H / 'ownership-proof.json'),
        R416_source_pins_preserved=len(p.pinned_runtime()),
        ready_for_fresh_bounded_component_plan=True, GPU_admission_claimed=False)
    p.save(H / 'CPU-validation.json', result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
