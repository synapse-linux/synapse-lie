# SPDX-License-Identifier: MIT
"""Freeze after requested Mini retirement; build artifacts are separate evidence."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
R, E = H.parents[2], H.parent
PRIOR = R / 'evidence/halo-q2-mini-nothink-mtp-20261108-r891'
CANONICAL = E / 'r888-q8-normal-delivery-model256k'
BUILD = E / 'r886-q8-weight-hint-normal-build-retry'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def main():
    assert not (H / 'masked-build-plan.json').exists(), 'Frozen scope already exists; do not repeat'
    predecessor = module('requested_Mini_retirement', H / 'mini-predecessor.py')
    try:
        prior = predecessor.bind_collected(PRIOR)
    except predecessor.NotReady as error:
        print(json.dumps(dict(state='WAITING_FOR_REQUESTED_MINI_RETIREMENT', reason=str(error),
            admitted=False, remote_action=False, new_GPU_work=False, future_grant=False)))
        return 75
    preparation = read(H / 'preparation.json');assert preparation['passed'] is True
    for name, pin in preparation['source_sha256'].items():assert sha(H / name) == pin, name
    for name in ('masked-build-method-checks.json', 'artifact-checks.json', 'bridge-checks.json'):
        record = read(H / name);assert record['passed'] is True
        for source, pin in record['source_sha256'].items():assert sha(H / source) == pin, source
    artifact = module('normal_Q8_build_artifact', H / 'artifact.py').bind_collected(BUILD)
    canonical = module('canonical_campaign_retirement', H / 'predecessor.py').bind_collected(CANONICAL)
    assert prior['previous_registry_event'] == canonical['registry_tail']
    assert artifact['label'] == 'lie-q8-weight-hint-normal-build-20261108-r886'
    assert artifact['boot_id'] == prior['boot_id']
    assert artifact['plan_sha256'] == read(H / 'normal-build-binding.json')['plan_sha256']
    keeper = module('SSM_weight_keeper', H / 'build-controller.py')
    p = read(H / 'validation-fixture.json')
    p['previous_registry_event'] = prior['registry_tail']
    assert p['boot_id'] == prior['boot_id'] and p['model_assets'] == prior['model_assets']
    source = keeper.HELPER_SOURCE + '\np=' + repr(p) + '\nPRIOR=' + repr(prior) + '\n' + r'''
base=Path(PRIOR['remote_root'])
for name,pin in PRIOR['local_terminal_receipt_sha256'].items():
 assert sha_file(base/name)==pin,name
release=json.loads((base/'release.json').read_bytes())
assert release['plan_sha256']==PRIOR['plan_sha256']
assert release['future_grant']is False and release['passed']is True
def absent(pid,start):
 try:fields=Path('/proc',str(pid),'stat').read_text().rsplit(') ',1)[1].split()
 except (FileNotFoundError,ProcessLookupError):return
 assert fields[0]in('Z','X')or int(fields[19])!=start,'Original owned identity remains live'
absent(PRIOR['supervisor_pid'],PRIOR['supervisor_start_ticks'])
for row in PRIOR['owned_identities']:
 absent(row['pid'],row['start_ticks'])
 assert not group_members(row['process_group']),'Original owned group remains live'
raw=Path(p['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==PRIOR['registry_tail'],'Fresh predecessor changed'
p['previous_registry_sha256']=digest(raw)
before=precheck(p)
assert not(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']).exists()
for row in p['installed_files']:
 path=Path(row['path'])
 assert path.stat().st_size==row['bytes']and sha_file(path)==row['sha256'],str(path)
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
precheck(p,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),registry_tail=PRIOR['registry_tail'],
 original_supervisor_absent=True,original_owned_groups_absent=True,KFD_empty=True,
 system_SDK_inputs_unchanged=True,model_metadata_unchanged=True,temperatures=thermal(p['cpu_limit_mc']),
 remote_stage=False,admitted=False,GPU_used=False,future_grant=False)))
'''
    argv = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
    result = subprocess.run(argv, input=source.encode(), capture_output=True, timeout=55)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    base = H / ('freeze-live-' + stamp)
    base.with_suffix('.stdout').write_bytes(result.stdout)
    base.with_suffix('.stderr').write_bytes(result.stderr)
    base.with_suffix('.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,
        read_only=True, new_GPU_work=False, source_sha256=hashlib.sha256(source.encode()).hexdigest())) + '\n')
    assert result.returncode == 0, result.stderr.decode(errors='replace')
    live = json.loads(result.stdout)
    assert live['passed'] is True and live['registry_tail'] == prior['registry_tail']
    p.update(previous_registry_sha256=live['previous_registry_sha256'],
        predecessor={k: prior[k] for k in ('label', 'plan_sha256', 'strong_sha256', 'release_sha256',
                                          'original_operational_passed')},
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
        authorization='Standing direct owner authorization for .157 inference optimization qualification, '
            'CPU100C and owner-waived FDs/ports. One bounded GPU-masked SSM weight-cache-policy '
            'candidate/sentinel build and complete fixture link after original canonical comparison AND requested Mini retirement. Numerical inputs remain fully source-capsule bound; only31actual system/SDK pins are remote prerequisites. '
            'Exact native code archives imported; four CPU CTests, full static WGP/ABI/policy audit '
            'and independent compile/link/image replay. No client/model/GPU execution, model payload '
            'hash, install, tuning, foreign cleanup, normal promotion or future grant.')
    p.pop('test_fixture_only_not_admission')
    p['local_freeze_validation'] = {n: sha(H / n) for n in ('freeze-build.py', 'predecessor.py', 'mini-predecessor.py',
        'artifact.py', 'preparation.json', 'masked-build-method-checks.json', 'artifact-checks.json', 'bridge-checks.json')}
    for name in keeper.STAGED:
        path = R / p['local_inputs'][name]
        assert path.stat().st_size == p['staged_sizes'][name] and sha(path) == p['staged_sha256'][name], name
    keeper.validate(p)
    (H / 'verified-predecessor.json').write_text(json.dumps(prior, indent=2) + '\n')
    (H / 'masked-build-plan.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
    (H / 'masked-build-plan.sha256').write_text(sha(H / 'masked-build-plan.json') + '\n')
    names = ['masked-build-plan.json', 'masked-build-plan.sha256', 'build-controller.py',
        'owned-build-helpers.py', 'build-case.py', 'build-review.py', 'launch-build.py', 'drive-build.py',
        'external-build-check.py', 'collect-build.py', 'safe-extraction.py']
    (H / 'launcher-inputs.json').write_text(json.dumps({n: sha(H / n) for n in names}, indent=2) + '\n')
    print(json.dumps(dict(passed=True, plan_sha256=sha(H / 'masked-build-plan.json'),
        predecessor_label=prior['label'], admitted=False, remote_stage=False, new_GPU_work=False, future_grant=False)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
