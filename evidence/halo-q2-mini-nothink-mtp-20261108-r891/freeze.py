# SPDX-License-Identifier: MIT
"""Freeze Mini only after actual R888 retirement, then fresh read-only gates."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[1]
PRIOR = H.parent / 'q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k'
sys.path.insert(0, str(H))
import predecessor


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert not (H / 'window-plan.json').exists(), 'Never replace a frozen scope'
    try:
        prior = predecessor.bind_collected(PRIOR)
    except predecessor.NotReady:
        print(json.dumps(dict(state='WAITING_FOR_R888_VERIFIED_RETIREMENT', admitted=False,
                              remote_stage=False, new_GPU_work=False)))
        return 75
    checks = read(H / 'host-controls.json')
    preparation = read(H / 'preparation.json')
    assert checks['passed'] and not checks['GPU_used']
    assert preparation['passed'] and preparation['original_test_helpers_identical']
    for name, expected in checks['source_sha256'].items():
        assert sha(H / name) == expected, name
    assert sha(H / 'normal-build-binding.json') == preparation['normal_build_binding_sha256']
    p = read(H / 'plan-draft.json')
    assert p['boot_id'] == prior['boot_id'] and p['model_assets'] == prior['model_assets']
    for name, local in p['local_inputs'].items():
        assert sha(R / local) == p['staged_sha256'][name], name
    p.update(previous_registry_event=prior['registry_tail'],
             previous_strong_path=str(Path(prior['remote_root']) / 'strong-closure.json'),
             previous_strong_sha256=prior['strong_sha256'],
             predecessor_state='R888 actual complete canonical campaign strongly closed, collected and externally verified.')
    runner = (H / 'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
    source = 'P=' + repr(p) + '\nPRIOR=' + repr(prior) + '\n' + runner + r'''
import shutil,socket
raw=Path(P['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==P['previous_registry_event'],'Registry predecessor changed'
P['previous_registry_sha256']=digest(raw)
before=precheck(P)
assert proc_start(PRIOR['supervisor_pid'])!=PRIOR['supervisor_start_ticks'],'Original R888 keeper remains'
for row in PRIOR['owned_identities']:
 assert proc_start(row['pid'])!=row['start_ticks'] and not group_members(row['process_group'])
assert not (Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']).exists()
assert shutil.disk_usage(Path(P['registry_path']).parents[3]).free>=P['collection_limits']['remote_disk_floor_bytes']
for name,pin in P['benchmark_source_manifest']['files'].items():
 f=Path(P['benchmark_source'])/name
 assert f.is_file() and not f.is_symlink() and sha_file(f)==pin,name
for name,pin in P['harbor_original_sources'].items():
 assert sha_file(Path(P['harbor_original_source_root'])/name)==pin,name
assert sha_file(P['harbor_executable'])==P['harbor_executable_sha256']
for port in (8000,19880):
 with socket.socket()as s:s.bind(('127.0.0.1',port))
precheck(P,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),previous_registry_event=P['previous_registry_event'],
 empty_KFD=True,endpoint_bind_checks=[8000,19880],model_metadata_unchanged=True,original_Mini_and_Harbor_verified=True,
 original_R888_identities_retired=True,remote_stage=False,GPU_used=False,temperatures=thermal(P['cpu_limit_mc']))))
'''
    command = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
               '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
               'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
    result = subprocess.run(command, input=source.encode(), capture_output=True, timeout=55)
    (H / 'fresh-predecessor.json').write_bytes(result.stdout)
    (H / 'fresh-predecessor.stderr').write_bytes(result.stderr)
    (H / 'fresh-predecessor-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode)) + '\n')
    assert result.returncode == 0, 'Fresh preflight failed; original stderr retained'
    live = json.loads(result.stdout)
    p['previous_registry_sha256'] = live['previous_registry_sha256']
    (H / 'prior-campaign-binding.json').write_text(json.dumps(prior, indent=2) + '\n')
    p['local_validation'] = {n: sha(H / n) for n in ['freeze.py', 'host-controls.json', 'preparation.json',
        'artifact.py', 'predecessor.py', 'normal-build-binding.json', 'prior-campaign-binding.json']}
    (H / 'window-plan.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
    (H / 'window-plan.sha256').write_text(sha(H / 'window-plan.json') + '\n')
    print(json.dumps(dict(frozen=True, plan_sha256=sha(H / 'window-plan.json'), label=p['label'], admitted=False)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
