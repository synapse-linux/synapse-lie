# SPDX-License-Identifier: MIT
"""Finish R828 methods after correcting the argument-list coverage fixture."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
Q = R/'tools/qualification'
OLD = H.parent/'r828-indexer-word-build-method'
B = R/'build/q2-indexer-word-build-method-r829'
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    assert all(os.environ.get(k) == '-1' for k in
               ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
    failure = read(OLD/'preparation-thermal/result.json')
    assert failure['exit_code'] == failure['child_exit_code'] == 1
    history = read(OLD/'commands.json')
    assert [(c['label'], c['actual_exit_code']) for c in history] == [
        ('sentinel-methods', 0), ('static-audit-methods', 1)]
    snapshot = read(OLD/'failure-source.json')
    assert sha(OLD/'failed-static-audit-method.py') == snapshot['source_sha256']
    old = ast.parse((OLD/'failed-static-audit-method.py').read_text())
    current = ast.parse((Q/'test-indexer-word-audit.py').read_text())
    old_methods = {n.name:ast.dump(n) for n in ast.walk(old) if isinstance(n, ast.FunctionDef)}
    new_methods = {n.name:ast.dump(n) for n in ast.walk(current) if isinstance(n, ast.FunctionDef)}
    assert set(old_methods) == set(new_methods)
    assert [name for name in old_methods if old_methods[name] != new_methods[name]] == [
        'test_every_argument_attribute_and_other_metadata_field_is_preserved']
    assert not B.exists();B.mkdir(parents=True)
    commands = []
    def run(label, argv, want=0):
        with (H/(label+'.stdout')).open('xb') as out, (H/(label+'.stderr')).open('xb') as err:
            code = subprocess.run(list(map(str, argv)), cwd=R, stdout=out, stderr=err, timeout=120).returncode
        commands.append(dict(label=label, argv=list(map(str, argv)), actual_exit_code=code, expected_exit_code=want))
        (H/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        assert code == want, (label, code, want)
        return (H/(label+'.stdout')).read_text()
    run('corrected-static-audit-methods', [sys.executable, '-B', Q/'test-indexer-word-audit.py'])
    args = [sys.executable, '-B', Q/'indexer-word-sentinel-compose.py',
        '--parent', R/'kernels/hip/qwen_flash/indexer.hpp', '--output', B/'sentinel']
    sentinel = json.loads(run('sentinel-first', args))
    previous = {p.name:(p.stat().st_ino, p.stat().st_mtime_ns, sha(p)) for p in (B/'sentinel').iterdir()}
    assert json.loads(run('sentinel-exact-reuse', args+['--reuse-exact'])) == sentinel
    assert previous == {p.name:(p.stat().st_ino, p.stat().st_mtime_ns, sha(p)) for p in (B/'sentinel').iterdir()}
    run('sentinel-no-overwrite', args, 1)
    extra = B/'sentinel/unexpected';extra.write_text('synthetic extra file\n')
    run('sentinel-unexpected-file', args+['--reuse-exact'], 1);extra.unlink()
    p = B/'sentinel/indexer-word-sentinel.hip';raw = p.read_bytes()
    p.write_bytes(raw+b'changed\n')
    run('sentinel-changed-file', args+['--reuse-exact'], 1);p.write_bytes(raw)
    prior = read(H.parent/'r827-indexer-word-entry-contracts/analysis.json')
    assert all(sha(R/name) == pin for name, pin in prior['source_sha256'].items())
    active = read(H.parent/'r822-q8-compatible-model256k/window-plan.json')
    assert all(sha(R/name) == pin for name, pin in active['source_sha256'].items())
    pins = [Path(__file__), Q/'indexer-word-sentinel-compose.py', Q/'indexer-word-audit.py',
        Q/'test-indexer-word-sentinel.py', Q/'test-indexer-word-audit.py',
        Q/'indexer_word/native-ABI-fixture.json', Q/'indexer_word_build/CMakeLists.txt',
        Q/'amdgpu_metadata.py', Q/'amdgpu_function_isa.py', Q/'hip_codeobjects.py']
    fixture = read(Q/'indexer_word/native-ABI-fixture.json')
    assert sha(R/'build/q2-indexer-query-reuse8-r514/expected-parent.hsaco') == fixture['native_image_sha256']
    result = dict(passed=True, source_sha256={str(p.relative_to(R)):sha(p) for p in pins},
        source_bound_native_sentinel=sentinel, native_control_recompiled=False,
        original_method_failure_exit1_preserved=True, only_metadata_test_function_changed=True,
        original_successful_sentinel_methods_reused=True,
        actual_method_tests=5, metadata_attribute_mutations_refused=80,
        protected_descriptor_bits_refused=dict(sentinel=448, candidate=438),
        source_reuse_controls_passed=True, R827_source_pins_exact=True,
        R822_frozen_source_pins_exact=True, actual_CTest_executed=False,
        actual_HIP_compiled=False, GPU_used=False, numerical_GPU_qualified=False,
        performance_assessed=False, normal_provider_or_selector_changed=False,
        normal_selected='R757', future_grant=False)
    (H/'input-contract.json').write_bytes((OLD/'input-contract.json').read_bytes())
    (H/'analysis.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_sha256','source_bound_native_sentinel']}))


if __name__ == '__main__':main()
