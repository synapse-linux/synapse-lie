# SPDX-License-Identifier: MIT
"""Independently reconcile CPU policy outputs; not a model-quality verdict."""
import hashlib
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    base = H / 'attempt7'; result = json.loads((base / 'analysis.json').read_bytes())
    assert result['passed'] and result['source_sha256'] == sha(H / 'build-local.py')
    assert sha(base / 'policy-probe') == result['executable_sha256']
    for name, want in result['source_identity'].items():
        assert sha(ROOT / name) == want
    for name, want in result['actual_compiler_dependency_sha256'].items():
        assert sha(ROOT / name) == want
    for name, want in result['probe_source_identity'].items():
        assert sha(H / name) == want
    rows = [json.loads(line) for line in (base / 'run-policy-probe.stdout').read_bytes().splitlines()]
    assert rows == result['rows'] and len(rows) == 8
    assert all(row['equal'] == (row['LIE'] == row['Gufo']) for row in rows)
    assert sum(row['equal'] for row in rows) == 2
    omitted = next(row for row in rows if row['case'] == 'omitted_nothink')
    assert omitted['LIE'] == dict(temperature=0, top_p=1, top_k=0, presence_penalty=0, frequency_penalty=0)
    assert math.isclose(omitted['Gufo']['temperature'], .7, abs_tol=2e-8)
    assert math.isclose(omitted['Gufo']['top_p'], .8, abs_tol=2e-8)
    assert omitted['Gufo']['top_k'] == 20 and omitted['Gufo']['presence_penalty'] == 1.5
    zero = next(row for row in rows if row['case'] == 'temperature_zero_only')
    assert zero['Gufo']['temperature'] == 0 and zero['Gufo']['presence_penalty'] == 1.5
    assert zero['LIE']['presence_penalty'] == 0
    stochastic = next(row for row in rows if row['case'] == 'explicit_nothink_all')
    assert stochastic['equal'] and stochastic['LIE_source_policy'] == dict(
        random=True, raw_argmax=False, verification_argmax=False)
    assert all(row['actual_exit_code'] == 0 for row in result['commands'])
    thermal = json.loads((H / 'attempt7-thermal/result.json').read_bytes())
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0 and max(thermal['peak_c'].values()) < 98
    failures = []
    for index in range(1, 7):
        t = H / ('attempt' + str(index) + '-thermal/result.json')
        old = json.loads(t.read_bytes()); assert old['exit_code'] == old['child_exit_code'] == 1
        failures.append(dict(path=str(t.relative_to(ROOT)), sha256=sha(t), actual_exit_code=1))
    elf = (base / 'CPU-ELF.stdout').read_text()
    assert 'Advanced Micro Devices X86-64' in elf and '.hip_fatbin' not in elf
    needed = [line.strip() for line in elf.splitlines() if '(NEEDED)' in line]
    assert len(needed) == 5 and not any(token in str(needed).lower() for token in
                                      ['libcuda', 'libamdhip', 'libhsa', 'librocblas'])
    out = dict(passed=True, CPU_only=True, source_sha256=sha(Path(__file__)),
        analysis_sha256=sha(base / 'analysis.json'), five_reported_controls_compared=True,
        cases=8, identical=2, differing=6, actual_compiler_dependencies=len(result['actual_compiler_dependency_sha256']),
        peak_C=max(thermal['peak_c'].values()), original_code_used_without_stubs=True,
        reference_assumes_no_server_CLI_sampling_override=True, source_policy_random_path_preserved=True,
        native_Mini_exact_HTTP_requests_or_sampling_not_reconstructed=True,
        model_cause_proven=False, native_Mini_or_harness_changed=False,
        actual_CMake_or_CTest=False, GPU_work=False, performance_measured=False,
        dependency_installed=False, local_preparation_failures=failures, future_grant=False)
    with (H / 'verification.json').open('x') as stream:
        json.dump(out, stream, indent=2); stream.write('\n')
    print(json.dumps(out))


if __name__ == '__main__':
    main()
