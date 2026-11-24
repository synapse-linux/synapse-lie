# SPDX-License-Identifier: MIT
"""Complete offline static audit of exact R830 objects, preserving both failures."""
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
    verified = read(P/'verification.json');strong = read(root/'strong-closure.json')
    assert verified['passed'] is False and verified['external_passed'] is True
    assert sha(root/'strong-closure.json') == verified['strong_sha256']
    assert sha(root/'release.json') == verified['release_sha256']
    assert read(H.parent/'r831-indexer-word-offline-audit/preparation-thermal/result.json')['exit_code'] == 1
    assert 'Mark numerical/ABI descriptor controls differ' in (
        H.parent/'r831-indexer-word-offline-audit/static-audit.stderr').read_text()
    for name, pin in strong['artifact_hashes'].items():assert sha(root/name) == pin, name
    sys.path.insert(0, str(Q))
    def module(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
        return m
    build = module('word_builder', Q/'indexer-word-build.py')
    assert build.inputs(workspace) == read(workspace/'input-contract.json')
    assert build.tests(workspace/'build/private-tests.xml') == 7
    logical = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']/'workspace/build/private/compile_commands.json'
    physical = workspace/'build/private/compile_commands.json'
    original_read = Path.read_bytes
    def mapped_read(path):
        return original_read(physical if path == logical else path)
    with patch.object(Path, 'read_bytes', mapped_read):
        records = build.commands(logical)
    assert records == read(physical) and len(records) == 11
    journal = read(workspace/'build/commands.json')
    assert [(r['name'], r['actual_exit_code'], r['timed_out']) for r in journal] == [
        ('configure', 0, False), ('compile', 0, False), ('CTest', 0, False), ('static-audit', 1, False)]
    commands = []
    def run(label, argv):
        with (H/(label+'.stdout')).open('xb') as out, (H/(label+'.stderr')).open('xb') as err:
            code = subprocess.run(list(map(str, argv)), cwd=R, stdout=out, stderr=err, timeout=120).returncode
        commands.append(dict(label=label, argv=list(map(str, argv)), actual_exit_code=code))
        (H/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        assert code == 0, (H/(label+'.stderr')).read_text()
    run('descriptor-methods', [sys.executable, '-B', Q/'test-indexer-word-audit.py'])
    argv = [sys.executable, '-B', Q/'indexer-word-audit.py',
        '--native-image', workspace/'inputs/native.hsaco', '--sentinel-object', workspace/'build/sentinel.o',
        '--candidate-object', workspace/'build/candidate.o', '--contract', workspace/'input-contract.json',
        '--readelf', '/usr/bin/llvm-readelf', '--objdump', '/usr/bin/llvm-objdump',
        '--output', H/'numerical-images']
    run('actual-static-audit', argv)
    audit = read(H/'numerical-images/ISA-audit.json');assert audit['passed']
    for name, pin in strong['artifact_hashes'].items():assert sha(root/name) == pin, name
    sources = [Path(__file__), Q/'hip_codeobjects.py', Q/'indexer-word-audit.py', Q/'test-indexer-word-audit.py']
    result = dict(passed=True, successful_actual_HIP_compilations_reused=2,
        successful_actual_CTests_replayed=7, actual_compile_units_replayed=11,
        original_R830_build_and_review_not_rewritten=True, original_R830_exit1_preserved=True,
        original_R831_descriptor_policy_failure_preserved=True,
        complete_argument_mutations_refused=80, protected_descriptor_bits_refused=dict(sentinel=448, candidate=432),
        instruction_prefetch_field_spec='AMDHSA gfx11 COMPUTE_PGM_RSRC3 bits9:4;128-byte units',
        descriptor_source='https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor',
        static_audit=audit, numerical_GPU_qualified=False, performance_measured=False,
        GPU_used=False, model_inference=False, native_control_recompiled=False,
        source_sha256={str(p.relative_to(R)):sha(p) for p in sources},
        normal_selected='R757', future_grant=False)
    (H/'analysis.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['static_audit', 'source_sha256']}))


if __name__ == '__main__':main()
