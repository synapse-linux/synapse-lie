# SPDX-License-Identifier: MIT
"""Freeze thinking Mini after full collected OFF coverage and fresh live checks."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R = H.parents[1]
PRIOR = H.parent / 'halo-q2-mini-nothink-mtp-20261108-r893'
sys.path.insert(0, str(H))
import predecessor


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    assert not (H/'window-plan.json').exists(), 'Never replace a frozen scope'
    try:
        prior = predecessor.bind_collected(PRIOR)
    except predecessor.NotReady:
        print(json.dumps(dict(waiting_for_complete_original_OFF_collection=True, frozen=False,
                              remote_work=False, GPU_used=False, future_grant=False)))
        return 75
    checks, preparation = read(H/'host-controls.json'), read(H/'preparation.json')
    assert checks['passed'] and checks['GPU_used'] is False
    assert preparation['passed'] and preparation['original_harness_pins_identical']
    for name, expected in checks['source_sha256'].items():
        assert sha(H/name) == expected, name
    assert sha(H/'normal-build-binding.json') == preparation['normal_build_binding_sha256']
    p = read(H/'plan-draft.json')
    assert p['boot_id'] == prior['boot_id'] and p['model_assets'] == prior['model_assets']
    assert p['server_sha256'] == prior['server_sha256']
    assert p['evaluation']['selected_tasks'] == prior['combined_original_Mini']['original_order']
    for name, local in p['local_inputs'].items():
        assert sha(R/local) == p['staged_sha256'][name], name
    p.update(previous_registry_event=prior['registry_tail'],
             previous_strong_path=str(Path(prior['remote_root'])/'strong-closure.json'),
             previous_strong_sha256=prior['strong_sha256'],
             predecessor_state='Complete original OFF1+18 collection/review/retirement verified; native failures retained.')
    source = ('P='+repr(p)+'\nPRIOR='+repr(prior)+'\n' +
              (H/'window-runner.py').read_text().split("if __name__ == '__main__':")[0] + r'''
import shutil,socket
raw=Path(P['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==P['previous_registry_event'],'Registry predecessor changed'
P['previous_registry_sha256']=digest(raw)
before=precheck(P)
for previous in (PRIOR,PRIOR['first_failed_window_binding']):
 assert sha_file(Path(previous['remote_root'])/'external-check.json')==previous['external_sha256']
 assert proc_start(previous['supervisor_pid'])!=previous['supervisor_start_ticks']
 for row in previous['owned_identities']:
  assert proc_start(row['pid'])!=row['start_ticks'] and not group_members(row['process_group'])
assert not(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']).exists()
assert shutil.disk_usage(Path(P['registry_path']).parents[3]).free>=P['collection_limits']['remote_disk_floor_bytes']
for name,pin in P['benchmark_source_manifest']['files'].items():
 path=Path(P['benchmark_source'])/name
 assert path.is_file()and not path.is_symlink()and sha_file(path)==pin,name
for name,pin in P['harbor_original_sources'].items():
 assert sha_file(Path(P['harbor_original_source_root'])/name)==pin,name
assert sha_file(P['harbor_executable'])==P['harbor_executable_sha256']
for port in(8000,19880):
 with socket.socket()as sock:sock.bind(('127.0.0.1',port))
precheck(P,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),previous_registry_event=P['previous_registry_event'],
 empty_KFD=True,endpoint_bind_checks=[8000,19880],model_metadata_unchanged=True,original_Mini_and_Harbor_verified=True,
 both_OFF_process_scopes_retired=True,remote_stage=False,GPU_used=False,temperatures=thermal(P['cpu_limit_mc']))))
''')
    ast.parse(source)
    argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
            'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
    result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=55)
    (H/'fresh-predecessor.json').write_bytes(result.stdout)
    (H/'fresh-predecessor.stderr').write_bytes(result.stderr)
    (H/'fresh-predecessor-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode))+'\n')
    assert result.returncode == 0, 'Fresh preflight failed; actual stderr retained'
    live = json.loads(result.stdout)
    p['previous_registry_sha256'] = live['previous_registry_sha256']
    (H/'prior-campaign-binding.json').write_text(json.dumps(prior,indent=2)+'\n')
    p['local_validation'] = {n:sha(H/n)for n in ['freeze.py','host-controls.json','preparation.json',
        'artifact.py','predecessor.py','normal-build-binding.json','prior-campaign-binding.json']}
    (H/'window-plan.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
    (H/'window-plan.sha256').write_text(sha(H/'window-plan.json')+'\n')
    print(json.dumps(dict(frozen=True,plan_sha256=sha(H/'window-plan.json'),label=p['label'],admitted=False)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
