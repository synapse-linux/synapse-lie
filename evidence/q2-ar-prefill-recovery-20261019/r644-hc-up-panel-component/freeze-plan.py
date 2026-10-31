# SPDX-License-Identifier: MIT
"""Freeze one component scope after verified R416 retirement and fresh live reads."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
P = H.parent / 'r641-attention-wave-model256k'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def local_ready():
    plan, checks = read(H / 'method-draft.json'), read(H / 'method-checks.json')
    assert checks['passed'] and checks['CPU_only'] and not checks['GPU_used']
    assert checks['plan_sha256'] == sha(H / 'method-draft.json')
    assert len(checks['negative_controls']) >= 40
    assert checks['owned_helpers_and_main_flow_preserved'] and checks['actual_nonzero_child_exit_preserved']
    assert checks['unchanged_owned_helpers']
    thermal = read(H / 'method-final-thermal/result.json')
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0 and thermal['reason'] is None
    for name, digest in checks['source_sha256'].items():
        assert sha(H / name) == digest, name
    for key, name in [('runner_source_sha256', 'window-runner.py'),
                      ('launcher_sha256', 'launch-window.py'), ('local_driver_sha256', 'drive-window.py')]:
        assert plan[key] == sha(H / name), name
    for name, path in plan['local_inputs'].items():
        assert sha(R / path) == plan['staged_sha256'][name], name
        assert (R / path).stat().st_size == plan['staged_sizes'][name], name
    for name, digest in plan['source_sha256'].items():
        assert sha(R / name) == digest, name
    assert plan['predecessor_pending_plan_sha256'] == sha(P / 'window-plan.json')
    return plan


def closed_predecessor(plan):
    prior,verified=read(P/'window-plan.json'),read(P/'verification.json')
    external=read(P/'external-check.json');driver=read(P/'actual-window-driver-result.json')
    root=P/prior['label'];strong_path,release_path=root/'strong-closure.json',root/'release.json'
    strong,release=read(strong_path),read(release_path)
    assert not driver['timeout']and driver['error']is None
    assert driver['actual_child_exit_code']==verified['actual_launch_exit']==0
    assert verified['passed']and verified['external_passed']and external['passed']
    assert sha(P/'external-check.py')==verified['external_checker_sha256']==prior['external_checker_sha256']
    assert not strong.get('retirement_errors')and not strong.get('closure_error')and not strong.get('model_error')
    assert len(external['scans'])==2
    assert all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
    assert strong['plan_sha256']==release['plan_sha256']==sha(P/'window-plan.json')
    assert sha(strong_path)==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(release_path)==verified['release_sha256']==external['release_sha256']
    assert release['future_grant']is False and release['lease_policy']=='owner-waived-five-fds'
    assert strong['passed']and release['passed']and strong['independent_review_exit_code']==0
    assert strong['commands']==[dict(case=c,index=i,actual_exit_code=0)for i,c in enumerate(prior['cases'])]
    replay=read(P/'independent-exact-CPU-replay.json')
    assert read(P/'replay-thermal/result.json')['exit_code']==0
    assert replay['passed']and replay['saved_review_exactly_reproduced']and replay['actual_CPU_replay']
    assert replay['saved_artifact_hashes_reverified_after_replay']
    assert replay['artifact_hashes_verified']==verified['artifact_hashes_verified']==len(strong['artifact_hashes'])==147
    for name,want in strong['artifact_hashes'].items():
        file=R/prior['local_inputs'][name]if name in ['qwen-bench']else root/name
        assert sha(file)==want,name
    assert plan['predecessor_pending']==prior['label']
    return prior,verified


def accept_live(plan, prior, verified, live):
    assert live['boot_id'] == plan['boot_id'] and not live['kfd']
    tail = live['tail']
    assert tail['boot_id'] == plan['boot_id']
    assert tail['event'] == 'window_release' and tail['label'] == prior['label']
    assert live['strong_sha256'] == verified['strong_sha256'] == tail['strong_closure_sha256']
    assert live['release_sha256'] == verified['release_sha256'] == tail['receipt_sha256']
    expected_receipt = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + prior['label'] + '/release.json'
    assert tail['receipt'] == expected_receipt and tail['future_grant'] is False
    assert live['model_stat'] == plan['model_assets']['qwen']['stat']
    assert live['memory_available_kib'] >= plan['min_memory_available_kib']
    assert live['disk_free_bytes'] >= plan['min_disk_free_bytes']
    assert live['CPU_mC'] and all(-20000 < value <= plan['cpu_limit_mc'] for value in live['CPU_mC'])


def main():
    assert not (H / 'window-plan.json').exists()
    fresh=read(H/'freeze-checks.json');outer=read(H/'window-review-checks.json')
    assert fresh['passed'] and fresh['CPU_only'] and not fresh['GPU_used']
    assert fresh['refusal_count']==17 and fresh['actual_R641_147_artifacts_and_exact_replay_reverified']
    assert outer['passed'] and outer['CPU_only'] and not outer['GPU_used']
    assert outer['inner_array_reader_mocked'] and outer['invalid_controls']>=30
    assert read(H/'freeze-final-tests-thermal/result.json')['exit_code']==0
    assert read(H/'window-review-corrected-thermal/result.json')['exit_code']==0
    for name,want in fresh['source_sha256'].items():assert sha(H/name)==want,name
    for name,want in outer['source_sha256'].items():assert sha(R/name)==want,name
    plan = local_ready()
    prior, verified = closed_predecessor(plan)
    code = r'''import hashlib,json,shutil,signal
from pathlib import Path
signal.alarm(30)
raw=Path(REGISTRY).read_bytes();tail=json.loads(raw.splitlines()[-1]);receipt=Path(tail['receipt']);s=Path(MODEL).stat()
cpu=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')
 if (d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]
print(json.dumps(dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
 registry_sha256=hashlib.sha256(raw).hexdigest(),tail=tail,
 strong_sha256=hashlib.sha256((receipt.parent/'strong-closure.json').read_bytes()).hexdigest(),
 release_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
 kfd=[p.name for p in Path('/sys/class/kfd/kfd/proc').iterdir()],
 model_stat=dict(device=s.st_dev,inode=s.st_ino,bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns),
 memory_available_kib=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')),
 disk_free_bytes=shutil.disk_usage(receipt.parent).free,CPU_mC=cpu)))
'''.replace('REGISTRY', repr(plan['registry_path'])).replace('MODEL', repr(plan['model_path']))
    result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
        input=code, text=True, capture_output=True, timeout=45)
    with (H / 'freeze-lookup.json').open('x') as stream:
        json.dump(dict(actual_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr), stream, indent=2)
    assert result.returncode == 0, result.stderr
    live = json.loads(result.stdout)
    accept_live(plan, prior, verified, live)
    with (H / 'freeze-live.json').open('x') as stream:
        json.dump(live, stream, indent=2)
        stream.write('\n')
    plan.pop('predecessor_pending')
    plan.pop('predecessor_pending_plan_sha256')
    plan.update(method_only_draft=False, previous_registry_event=live['tail'],
        previous_registry_sha256=live['registry_sha256'], method_checks_sha256=sha(H / 'method-checks.json'),
        predecessor=dict(label=prior['label'], plan_sha256=sha(P / 'window-plan.json'),
            strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
            workload_passed=verified['passed'], actual_exit_code=verified['actual_launch_exit'],
            independent_retirement_verified=True),
        source_has_frozen_uncommitted_qualification_updates=True,
        analysis_source_sha256={str(path.relative_to(R)):sha(path) for path in H.glob('*.py')})
    spec = importlib.util.spec_from_file_location('reuse4_scope', H / 'window-runner.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.validate_scope(plan, H / 'not-created')
    raw = (json.dumps(plan, sort_keys=True, indent=2) + '\n').encode()
    with (H / 'window-plan.json').open('xb') as stream:
        stream.write(raw)
    digest = hashlib.sha256(raw).hexdigest()
    with (H / 'window-plan.sha256').open('x') as stream:
        stream.write(digest + '\n')
    print(json.dumps(dict(label=plan['label'], plan_sha256=digest, GPU_started=False,
                         predecessor_release_verified=True, cases=plan['cases'])))


if __name__ == '__main__':
    main()
