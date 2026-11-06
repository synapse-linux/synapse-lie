# SPDX-License-Identifier: MIT
"""Synthetic receipt checks and real pre-network refusal while Mini is open."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('freezer', H / 'freeze-build.py')
freezer = importlib.util.module_from_spec(spec);spec.loader.exec_module(freezer)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def fixture(base, defect=None):
    base.mkdir()
    raw = (freezer.MINI / 'window-plan.json').read_bytes()
    plan = json.loads(raw)
    root = base / plan['label'];root.mkdir()
    (base / 'window-plan.json').write_bytes(raw)
    (base / 'window-plan.sha256').write_text(sha(base / 'window-plan.json'))
    (root / 'plan.json').write_bytes(raw)
    (root / 'fixture.txt').write_text('CPU metadata fixture; not original task or live closure')
    strong = dict(label=plan['label'], plan_sha256=sha(root / 'plan.json'), passed=False,
                  owned_identities=[dict(pid=424242, start_ticks=1, process_group=424242)],
                  artifact_hashes={'fixture.txt': sha(root / 'fixture.txt')})
    (root / 'strong-closure.json').write_text(json.dumps(strong))
    release = dict(plan_sha256=sha(root / 'plan.json'), strong_closure_sha256=sha(root / 'strong-closure.json'), future_grant=False)
    if defect == 'future':release['future_grant'] = True
    (root / 'release.json').write_text(json.dumps(release))
    tail = dict(event='window_release', label=plan['label'], boot_id=plan['boot_id'], future_grant=False,
        receipt='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + plan['label'] + '/release.json',
        receipt_sha256=sha(root / 'release.json'), strong_closure_sha256=sha(root / 'strong-closure.json'))
    external = dict(passed=True, model_metadata_unchanged=True, release_sha256=sha(root / 'release.json'),
        container_query_exit=0, owned_containers_remaining=[], registry_tail=tail,
        scans=[dict(kfd=[], owned_pids=[], groups={'424242': []}) for _ in range(2)])
    if defect == 'KFD':external['scans'][1]['kfd'] = [123]
    if defect == 'owned-pid':external['scans'][1]['owned_pids'] = [424242]
    if defect == 'owned-group':external['scans'][1]['groups']['424242'] = [424242]
    if defect == 'missing-group':external['scans'][1]['groups'] = {}
    if defect == 'one-scan':external['scans'] = external['scans'][:1]
    if defect == 'model-stat':external['model_metadata_unchanged'] = False
    if defect == 'container':external['owned_containers_remaining'] = ['CPU-fixture']
    if defect == 'container-query':external['container_query_exit'] = 1
    if defect == 'boolean-exit':external['container_query_exit'] = False
    if defect == 'other-label':tail['label'] = 'other'
    if defect == 'other-receipt':tail['receipt'] = '/foreign/release.json'
    if defect == 'other-boot':tail['boot_id'] = 'other'
    (root / 'external-check.json').write_text(json.dumps(external))
    verified = dict(passed=True, inventory_verified=True, external_passed=True,
        plan_sha256=sha(root / 'plan.json'), strong_sha256=sha(root / 'strong-closure.json'),
        release_sha256=sha(root / 'release.json'), artifact_hashes_verified=1, original_operational_passed=False)
    if defect == 'unverified':verified['inventory_verified'] = False
    if defect == 'wrong-inventory-count':verified['artifact_hashes_verified'] = 2
    (base / 'collection-verification.json').write_text(json.dumps(verified))
    meta = dict(passed=True, strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
                external_sha256=sha(root / 'external-check.json'))
    (base / 'collection-preflight.stdout').write_text(json.dumps(meta))
    (root / 'admission.json').write_text(json.dumps(dict(supervisor_pid=424242, supervisor_start_ticks=1)))
    if defect == 'changed-artifact':(root / 'fixture.txt').write_text('changed')
    if defect == 'changed-external':(root / 'external-check.json').write_text('{}')
    if defect == 'changed-plan':(root / 'plan.json').write_text('{}')
    if defect == 'missing-collection':(base / 'collection-verification.json').unlink()
    return base


refused = []
with tempfile.TemporaryDirectory(prefix='q8-closure-CPU-') as temp:
    root = Path(temp)
    _, verified, _, _ = freezer.closed_predecessor(fixture(root / 'valid'), root)
    assert verified['original_operational_passed'] is False  # Preserve original failure; retirement is separate.
    for name in ['future', 'KFD', 'owned-pid', 'owned-group', 'missing-group', 'one-scan',
                 'model-stat', 'container', 'container-query', 'boolean-exit', 'other-label',
                 'other-receipt', 'other-boot', 'unverified', 'wrong-inventory-count',
                 'changed-artifact', 'changed-external', 'changed-plan', 'missing-collection']:
        path = fixture(root / name, name)
        try:freezer.closed_predecessor(path, root)
        except (ValueError, OSError):refused.append(name)
        else:raise AssertionError('Incomplete closure was accepted: ' + name)

# The real current source must refuse before SSH or plan creation while its
# authoritative local completed collection is absent. Never launch anything.
assert not (freezer.MINI / 'collection-verification.json').exists()
assert not (H / 'masked-build-plan.json').exists()
result = subprocess.run([sys.executable, '-B', str(H / 'freeze-build.py')], capture_output=True, text=True, timeout=15)
assert result.returncode == 1 and 'Original Mini closure/collection is not yet complete' in result.stderr
assert not (H / 'masked-build-plan.json').exists() and not (H / 'preflight-exit.json').exists()
report = dict(passed=True, CPU_only=True, synthetic_closure_mutants_refused=len(refused), refusal_names=refused,
    actual_current_incomplete_Mini_CLI_exit=result.returncode, actual_refusal_before_remote_preflight=True,
    original_task_quality_failure_preserved=True, actual_admission_plan_created=False,
    actual_real_Mini_closure_proven=False, remote_stage=False, GPU_used=False, future_grant=False)
with (H / 'freeze-contract-checks.json').open('x') as output:
    json.dump(report, output, indent=2);output.write('\n')
print(json.dumps(report))
