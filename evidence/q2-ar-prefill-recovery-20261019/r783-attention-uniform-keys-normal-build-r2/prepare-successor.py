# SPDX-License-Identifier: MIT
"""Copy the failed build method with only identity, include proof and predecessor changes."""
import ast
from pathlib import Path

H = Path(__file__).resolve().parent
OLD = H.parent / 'r782-attention-uniform-keys-normal-build'
assert not (H / 'workspace-export.json').exists()
for name in ('build-normal.py', 'build-review.py', 'normal-key-contract.CMakeLists.txt',
             'verify-export.py', 'prepare.py', 'freeze-build.py'):
    s = (OLD / name).read_text().replace('20261106-r782', '20261106-r783')
    if name == 'prepare.py':
        before = "for name, digest in host['source_sha256'].items():\n    assert sha(ROOT / name) == digest, name"
        after = """correction = read(E / 'r782-attention-uniform-keys-normal-build/include-path-correction.json')
assert correction['passed'] and correction['exact_inverse']
corrected_cmake = ROOT / 'cmake/qwen-attention-tagged-model.cmake'
assert sha(corrected_cmake) == correction['corrected_cmake_sha256']
old_include = '      "${root}/include" "${root}/kernels/hip" "${root}/tools/qualification" "${generated}")'
new_include = '      "${root}/include" "${root}/kernels/hip" "${root}/kernels/hip/qwen_flash"\\n      "${root}/tools/qualification" "${generated}")'
assert corrected_cmake.read_text().count(new_include) == 1
inverse = corrected_cmake.read_bytes().replace(new_include.encode(), old_include.encode())
assert hashlib.sha256(inverse).hexdigest() == correction['previous_cmake_sha256']
for name, digest in host['source_sha256'].items():
    actual = hashlib.sha256(inverse).hexdigest() if name == 'cmake/qwen-attention-tagged-model.cmake' else sha(ROOT / name)
    assert actual == digest, name
(H / 'reused-host-checks.json').write_text(json.dumps(dict(passed=True,
    previous_checks_sha256=sha(local / 'local-checks.json'), actual_programs_reused=14,
    only_source_delta='canonical sibling header include directory',
    corrected_cmake_sha256=sha(corrected_cmake), old_cmake_exact_inverse=True,
    unaffected_host_sources_exact=True, no_new_host_execution_claim=True), indent=2) + '\\n')"""
        assert before in s
        s = s.replace(before, after)
    if name == 'freeze-build.py':
        s = s.replace('Freeze one masked HC build only after R758 collection and external release pass.',
                      'Freeze corrected normal build after the verified failed R782 release.')
        s = s.replace("prior_path = E / 'r780-attention-uniform-keys-model256k'",
                      "prior_path = E / 'r782-attention-uniform-keys-normal-build'")
        s = s.replace("prior = read(prior_path / 'window-plan.json')",
                      "prior = read(prior_path / 'masked-build-plan.json')")
        s = s.replace("assert v['passed'] and v['external_passed'] and x['passed']", """assert not v['passed'] and v['external_passed'] and x['passed']
assert v['artifact_hashes_verified'] == 7075
assert read(prior_path / 'failure-diagnosis.json')['actual_build_exit_code'] == 1
assert read(H / 'reused-host-checks.json')['passed']
assert read(H / 'actual-export-check.json')['passed']
assert read(H / 'actual-export-check.json')['package_sha256'] == export['archive_sha256']""")
        s = s.replace("assert strong['passed'] is True and release['passed'] is True and release['future_grant'] is False",
                      "assert not strong['passed'] and not release['passed'] and release['future_grant'] is False\nassert strong['commands'] == [dict(role='build', actual_exit_code=1)]")
        s = s.replace("plan_sha256=sha(prior_path / 'window-plan.json')",
                      "plan_sha256=sha(prior_path / 'masked-build-plan.json')")
        s = s.replace('workload_passed=True, independent_retirement_verified=True',
                      'workload_passed=False, failure_preserved=True, independent_retirement_verified=True')
    if name.endswith('.py'):
        ast.parse(s)
    (H / name).write_text(s)
print('Successor scripts prepared; no remote operation or admission.')
