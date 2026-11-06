# SPDX-License-Identifier: MIT
"""Retain a real linker failure, completed CTests and independent retirement."""
import hashlib
import importlib.util
import json
from pathlib import Path
import xml.etree.ElementTree as ET

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    p = read(H / 'masked-build-plan.json')
    root = H / p['label']
    v, x = read(H / 'verification.json'), read(H / 'external-check.json')
    strong, release = read(root / 'strong-closure.json'), read(root / 'release.json')
    assert sha(H / 'masked-build-plan.json') == sha(root / 'plan.json') == strong['plan_sha256'] == release['plan_sha256']
    assert sha(root / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
    assert sha(root / 'release.json') == v['release_sha256'] == x['release_sha256']
    assert v['passed'] is False and strong['passed'] is False and release['passed'] is False
    assert v['external_passed'] and x['passed'] and x['receipts_match']
    assert x['boot_matches'] and x['model_metadata_unchanged'] and release['future_grant'] is False
    assert read(H / 'external-check-exit.json')['actual_exit_code'] == 0
    assert read(H / 'collection-transport-exit.json')['actual_exit_code'] == 0
    assert len(x['scans']) == 2 and all(not s['owned_pids'] and not s['kfd'] and not any(s['groups'].values()) for s in x['scans'])
    assert v['artifact_hashes_verified'] == len(strong['artifact_hashes']) == 7158
    for name, pin in strong['artifact_hashes'].items():
        assert sha(root / name) == pin, name
    assert strong['commands'] == [dict(role='build', actual_exit_code=1)]
    assert read(H / 'actual-masked-build-driver-result.json')['actual_child_exit_code'] == 1
    build = root / 'workspace/build'
    journal = read(build / 'commands.json')
    failed = [r for r in journal if r['actual_exit_code'] != 0]
    assert len(failed) == 1 and failed[0]['label'] == 'link-control-bench' and failed[0]['actual_exit_code'] == 1
    assert all(r['actual_exit_code'] == 0 for r in journal if r not in failed)
    tests = ET.parse(build / 'CTest.xml').getroot().findall('testcase')
    assert len(tests) == 12 and all(t.get('status', 'run') == 'run' and all(t.find(tag) is None for tag in ('failure', 'error', 'skipped')) for t in tests)
    linker = build / 'link-control-bench.stderr'
    assert 'batch.cpp.o' in linker.read_text() and 'undefined reference' in linker.read_text()
    assert 'Executor::Moe(' in linker.read_text()
    spec = importlib.util.spec_from_file_location('current_strong_ABI_reader', R / 'tools/qualification/q8-generic-cu-model-build.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    old = H.parent / 'r820-q8-caller-ABI-compatibility/ABI-normal-r2/original-executor.o'
    a, b = helper.strong_executor_exports(old), helper.strong_executor_exports(build / 'control/executor.cpp.o')
    missing = {n: h for n, h in a.items() if n not in b}
    assert len(missing) == 3 and all(any(('Executor::' + m + '(') in human for m in ('Moe', 'MoePrepare', 'MoeShared')) for human in missing.values())
    observations = [row for path in root.glob('*.observations.json') for row in read(path)]
    peaks = {key: max(v['sensors'][key] for v in observations if key in v['sensors']) for key in ('k10temp/temp1_input', 'amdgpu/temp1_input')}
    assert peaks['k10temp/temp1_input'] <= 100000
    result = dict(schema='lie.q8-semantic-model-build-failure.v1', passed=False,
        failure_evidence_verified=True, label=p['label'], plan_sha256=sha(H / 'masked-build-plan.json'),
        failed_command='link-control-bench', actual_build_exit_code=1,
        actual_CTests=12, CTests_all_passed=True, complete_paired_model_build=False,
        retained_batch_requires_legacy_Moe_symbol=True, missing_original_strong_executor_symbols=missing,
        artifact_hashes_verified=7158, external_retirement_passed=True, thermal_peaks_mc=peaks,
        strong_sha256=v['strong_sha256'], release_sha256=v['release_sha256'], released_at=release['released_at'],
        numerical_GPU_compilations=0, GPU_masked=True, GPU_used=False, model_inference=False,
        model_performance_measured=False, normal_artifact_promoted=False, future_grant=False,
        next_action='Preserve all three original helper ABI symbols with default-false delegating overloads;require exact strong-symbol superset before archive/link,then a fresh corrected masked build.')
    (H / 'analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
