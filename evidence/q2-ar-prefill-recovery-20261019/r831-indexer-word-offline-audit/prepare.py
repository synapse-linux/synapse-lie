# SPDX-License-Identifier: MIT
"""Audit R830's exact successful objects offline; do not rewrite its failure."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

H = Path(__file__).resolve().parent
R = H.parents[2]
Q = R/'tools/qualification'
P = H.parent/'r830-indexer-word-build'
read = lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    assert all(os.environ.get(k) == '-1' for k in
               ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
    p = read(P/'masked-build-plan.json');root = P/p['label'];workspace = root/'workspace'
    verification = read(P/'verification.json')
    assert verification['passed'] is False and verification['external_passed'] is True
    strong = read(root/'strong-closure.json')
    assert sha(root/'strong-closure.json') == verification['strong_sha256']
    assert sha(root/'release.json') == verification['release_sha256']
    for name, pin in strong['artifact_hashes'].items():assert sha(root/name) == pin, name
    journal = read(workspace/'build/commands.json')
    assert [(j['name'], j['actual_exit_code']) for j in journal] == [
        ('configure', 0), ('compile', 0), ('CTest', 0), ('static-audit', 1)]
    assert all(j['timed_out'] is False for j in journal)
    def module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        return m
    sys.path.insert(0, str(Q))
    import hip_codeobjects as fixed
    original = module('original_extractor', workspace/'tools/qualification/hip_codeobjects.py')
    old = ast.parse((workspace/'tools/qualification/hip_codeobjects.py').read_bytes())
    new = ast.parse((Q/'hip_codeobjects.py').read_bytes())
    funcs = lambda tree:{n.name:ast.dump(n) for n in tree.body if isinstance(n, ast.FunctionDef)}
    a, b = funcs(old), funcs(new)
    assert set(a) == set(b) and [n for n in a if a[n] != b[n]] == ['extract_codeobjects']
    native = workspace/'inputs/native.hsaco'
    failure = subprocess.CompletedProcess([], 1, b'', b'Unsupported EM_AMDGPU')
    with patch.object(original.subprocess, 'run', return_value=failure):
        try:original.extract_codeobjects(native, H/'original-tool-refusal')
        except ValueError:pass
        else:raise AssertionError('Old standalone architecture failure not reproduced')
    with patch.object(fixed.subprocess, 'run', side_effect=AssertionError('Standalone ELF called objcopy')):
        extracted = fixed.extract_codeobjects(native, H/'direct-native')
        assert len(extracted) == 1 and sha(extracted[0]) == sha(native)
        for label, raw in [('truncated-header', native.read_bytes()[:32]),
                           ('truncated-table', native.read_bytes()[:-1])]:
            path = H/(label+'.hsaco');path.write_bytes(raw)
            try:fixed.extract_codeobjects(path, H/(label+'-extraction'))
            except (ValueError, AssertionError):pass
            else:raise AssertionError('Malformed standalone ELF accepted')
    candidate = workspace/'build/candidate.o'
    images = fixed.extract_codeobjects(candidate, H/'host-object-route')
    assert len(images) == 1
    with patch.object(fixed.subprocess, 'run', side_effect=AssertionError('Direct code object called objcopy')):
        again = fixed.extract_codeobjects(images[0], H/'direct-candidate')
    assert len(again) == 1 and sha(again[0]) == sha(images[0])
    build = module('actual_builder', Q/'indexer-word-build.py')
    assert build.inputs(workspace) == read(workspace/'input-contract.json')
    assert build.tests(workspace/'build/private-tests.xml') == 7
    # Compile records contain their original remote logical paths. The source
    # audit remains original; path equality is checked using the original root,
    # not by editing or re-running any compiler command.
    records = read(workspace/'build/private/compile_commands.json')
    assert len(records) == 11
    argv = [sys.executable, '-B', str(Q/'indexer-word-audit.py'),
        '--native-image', str(native), '--sentinel-object', str(workspace/'build/sentinel.o'),
        '--candidate-object', str(candidate), '--contract', str(workspace/'input-contract.json'),
        '--readelf', '/usr/bin/llvm-readelf', '--objdump', '/usr/bin/llvm-objdump',
        '--output', str(H/'numerical-images')]
    with (H/'static-audit.stdout').open('xb') as out, (H/'static-audit.stderr').open('xb') as err:
        code = subprocess.run(argv, cwd=R, stdout=out, stderr=err, timeout=120).returncode
    (H/'commands.json').write_text(json.dumps([dict(argv=argv, actual_exit_code=code)], indent=2)+'\n')
    assert code == 0, (H/'static-audit.stderr').read_text()
    audit = read(H/'numerical-images/ISA-audit.json')
    assert audit['passed']
    for name, pin in strong['artifact_hashes'].items():assert sha(root/name) == pin, name
    result = dict(passed=True, original_R830_build_and_review_not_rewritten=True,
        original_static_failure_exit_code=1, successful_actual_HIP_compilations_reused=2,
        successful_actual_CTests_reused=7, frozen_artifact_hashes_reverified=len(strong['artifact_hashes']),
        standalone_without_objcopy_and_unchanged_host_route_verified=True,
        only_extractor_function_changed=True, static_audit=audit,
        source_sha256={str(p.relative_to(R)):sha(p) for p in [Path(__file__), Q/'hip_codeobjects.py', Q/'indexer-word-audit.py']},
        GPU_used=False, model_inference=False, numerical_GPU_qualified=False,
        performance_measured=False, native_control_recompiled=False,
        normal_selected='R757', future_grant=False)
    (H/'analysis.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['static_audit', 'source_sha256']}))


if __name__ == '__main__':main()
