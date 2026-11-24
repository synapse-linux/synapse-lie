# SPDX-License-Identifier: MIT
"""Pin the actual closed R843 release and fresh live state; never start inference."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
PRIOR = H.parent / 'q2-ar-prefill-recovery-20261019/r843-indexer-word-model256k'


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def main():
    assert not (H/'window-plan.json').exists(), 'Frozen plan already exists'
    completed = json.loads((PRIOR/'completion-result.json').read_bytes())
    verified = json.loads((PRIOR/'verification.json').read_bytes())
    assert completed['passed'] and completed['actual_exit_code'] == 0
    assert verified['passed'] and verified['external_passed']
    assert verified['artifact_hashes_verified'] == 109
    previous = json.loads((PRIOR/'window-plan.json').read_bytes())
    closed = PRIOR/previous['label']
    for name, key in (('strong-closure.json','strong_sha256'),('release.json','release_sha256')):
        assert sha(closed/name) == verified[key]
    assert json.loads((PRIOR/'external-check.json').read_bytes())['passed']
    checks = json.loads((H/'host-controls.json').read_bytes())
    assert checks['passed'] and not checks['GPU_used']
    for name, digest in checks['source_sha256'].items():
        assert sha(H/name) == digest, name
    plan = json.loads((H/'plan-draft.json').read_bytes())
    for name, path in plan['local_inputs'].items():
        assert sha(ROOT/path) == plan['staged_sha256'][name], name
    # Reuse the already-qualified keeper's actual read-only guards. No worker/main
    # entry is included, no run directory is created, and no registry is written.
    runner = (H/'window-runner.py').read_text()
    runner = runner[:runner.index("if __name__ == '__main__':")]
    remote = 'P='+repr(plan)+'\nPRIOR='+repr(previous)+'\nV='+repr(verified)+'\n'+runner+r'''
import shutil
root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/PRIOR['label']
assert sha_file(root/'strong-closure.json') == V['strong_sha256']
assert sha_file(root/'release.json') == V['release_sha256']
closed=json.loads((root/'strong-closure.json').read_bytes())
for owned in closed['owned_identities']:
    assert proc_start(owned['pid']) != owned['start_ticks'] or not group_members(owned['process_group'])
    assert not group_members(owned['process_group']), 'Previous owned process group remains'
assert not (root.parent/P['label']).exists(), 'Run namespace already exists'
assert not (root.parent/'lie-hc-down-panel-pair-build-20261107-r847').exists(), 'R847 was staged'
raw = Path(P['registry_path']).read_bytes(); tail = json.loads(raw.splitlines()[-1])
assert tail['event']=='window_release' and tail['label']==PRIOR['label']
assert tail['receipt_sha256']==V['release_sha256']
assert tail['strong_closure_sha256']==V['strong_sha256']
admission=json.loads((root/'admission.json').read_bytes())
old_pid=admission['supervisor_pid']
assert proc_start(old_pid)!=admission['supervisor_start_ticks'] or not group_members(old_pid), 'Old keeper remains'
P.update(previous_registry_sha256=digest(raw), previous_registry_event=tail,
         previous_strong_path=str(root/'strong-closure.json'), previous_strong_sha256=V['strong_sha256'])
precheck(P)
assert shutil.disk_usage(root.parent).free >= P['collection_limits']['remote_disk_floor_bytes']
for name, expected in P['benchmark_source_manifest']['files'].items():
    path=Path(P['benchmark_source'])/name
    assert path.is_file() and not path.is_symlink() and sha_file(path)==expected, name
for name, expected in P['harbor_original_sources'].items():
    assert sha_file(Path(P['harbor_original_source_root'])/name)==expected, name
assert sha_file(P['harbor_executable'])==P['harbor_executable_sha256']
print(json.dumps(dict(passed=True, previous_registry_sha256=digest(raw), previous_registry_event=tail,
 previous_strong_path=P['previous_strong_path'], previous_strong_sha256=V['strong_sha256'],
 empty_KFD=True, model_metadata_unchanged=True, original_Mini_and_Harbor_verified=True,
 remote_disk_free=shutil.disk_usage(root.parent).free, temperatures=thermal(P['cpu_limit_mc']),
 new_GPU_work=False, future_grant=False)))
'''
    command = ['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
               '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',
               'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
    result = subprocess.run(command, input=remote.encode(), capture_output=True, timeout=90)
    (H/'fresh-predecessor.json').write_bytes(result.stdout)
    (H/'fresh-predecessor.stderr').write_bytes(result.stderr)
    (H/'fresh-predecessor-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode, GPU_used=False))+'\n')
    assert result.returncode == 0, result.stderr.decode(errors='replace')
    fresh = json.loads(result.stdout); assert fresh['passed']
    for key in ('previous_registry_sha256','previous_registry_event','previous_strong_path','previous_strong_sha256'):
        plan[key] = fresh[key]
    plan['local_validation'] = {name:sha(H/name) for name in ('host-controls.json','preparation.json','freeze.py')}
    data = (json.dumps(plan, sort_keys=True, indent=2)+'\n').encode()
    with (H/'window-plan.json').open('xb') as output: output.write(data)
    digest = hashlib.sha256(data).hexdigest()
    with (H/'window-plan.sha256').open('x') as output: output.write(digest+'\n')
    print(json.dumps(dict(frozen=True, plan_sha256=digest, label=plan['label'], GPU_admitted=False, future_grant=False)))


if __name__ == '__main__':
    main()
