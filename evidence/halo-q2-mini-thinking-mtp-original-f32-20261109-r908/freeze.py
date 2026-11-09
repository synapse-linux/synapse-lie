# SPDX-License-Identifier: MIT
"""Bind the latest failed-but-retired qualification, then fresh live Mini gates."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[1]
PRIOR = H.parent/'q2-ar-prefill-recovery-20261019/r907-original-f32-final-continuation'
LABEL = 'lie-original-f32-final-continuation-20261109-r907'
read = lambda p: json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    assert not (H/'window-plan.json').exists(), 'Never overwrite a frozen scope'
    checks, prep = read(H/'host-controls.json'), read(H/'preparation.json')
    assert checks['passed'] and not checks['GPU_used'] and prep['passed']
    for name, pin in checks['source_sha256'].items():
        assert sha(H/name) == pin, name
    v = read(PRIOR/'verification.json')
    assert v['external_passed'] and v['passed'] is False
    assert read(PRIOR/'external-check-exit.json')['actual_exit_code'] == 0
    prior = PRIOR/LABEL
    strong, ad = read(prior/'strong-closure.json'), read(prior/'admission.json')
    assert sha(prior/'strong-closure.json') == v['strong_sha256']
    assert sha(prior/'release.json') == v['release_sha256']
    assert read(prior/'release.json')['strong_closure_sha256'] == v['strong_sha256']
    assert strong['passed'] is False
    for name, pin in strong['artifact_hashes'].items():
        assert sha(prior/name) == pin, name
    p = read(H/'plan-draft.json')
    for name, local in p['local_inputs'].items():
        assert sha(R/local) == p['staged_sha256'][name], name
    p.update(previous_registry_event=read(PRIOR/'external-check.json')['registry_tail'],
        previous_strong_sha256=v['strong_sha256'],
        predecessor_state='R907 failed loaded-image qualification retained; fully retired and externally verified. No tiled candidate promoted.')
    p['previous_strong_path'] = str(Path(p['previous_registry_event']['receipt']).parent/'strong-closure.json')
    p['previous_registry_sha256'] = None
    source = ('P='+repr(p)+'\nAD='+repr(ad)+'\nOWNED='+repr(strong['owned_identities'])+'\n'+
        (H/'window-runner.py').read_text().split("if __name__ == '__main__':")[0]+r'''
import shutil,socket
raw=Path(P['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==P['previous_registry_event']
P['previous_registry_sha256']=digest(raw)
before=precheck(P)
assert proc_start(AD['supervisor_pid'])!=AD['supervisor_start_ticks']
for row in OWNED:
 assert proc_start(row['pid'])!=row['start_ticks'] and not group_members(row['process_group'])
assert not(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']).exists()
assert shutil.disk_usage(Path(P['registry_path']).parents[3]).free>=P['collection_limits']['remote_disk_floor_bytes']
for name,pin in P['benchmark_source_manifest']['files'].items():
 path=Path(P['benchmark_source'])/name
 assert path.is_file()and not path.is_symlink()and sha_file(path)==pin,name
for name,pin in P['harbor_original_sources'].items():
 assert sha_file(Path(P['harbor_original_source_root'])/name)==pin,name
assert sha_file(P['harbor_executable'])==P['harbor_executable_sha256']
for port in (8000,19880):
 with socket.socket()as s:s.bind(('127.0.0.1',port))
precheck(P,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),
 original_Mini_and_Harbor_verified=True,latest_owned_scope_retired=True,
 empty_KFD=True,model_metadata_unchanged=True,temperatures=thermal(P['cpu_limit_mc']),
 remote_stage=False,GPU_used=False,future_grant=False)))
''')
    ast.parse(source)
    result = subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
        '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
        input=source.encode(),capture_output=True,timeout=55)
    (H/'fresh-predecessor.json').write_bytes(result.stdout)
    (H/'fresh-predecessor.stderr').write_bytes(result.stderr)
    (H/'fresh-predecessor-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode))+'\n')
    assert result.returncode == 0, 'Fresh preflight failed; exact stderr retained'
    p['previous_registry_sha256'] = json.loads(result.stdout)['previous_registry_sha256']
    p['local_validation'] = {n:sha(H/n)for n in ('freeze.py','host-controls.json','preparation.json','normal-build-binding.json')}
    (H/'window-plan.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
    (H/'window-plan.sha256').write_text(sha(H/'window-plan.json')+'\n')
    print(json.dumps(dict(frozen=True,label=p['label'],plan_sha256=sha(H/'window-plan.json'),admitted=False,future_grant=False)))


if __name__ == '__main__':
    main()
