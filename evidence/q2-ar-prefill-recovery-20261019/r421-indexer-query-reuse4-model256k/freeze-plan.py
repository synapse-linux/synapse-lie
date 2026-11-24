# SPDX-License-Identifier: MIT
"""Freeze the shared four-query model comparison after CPU and live checks."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def module(path):
    spec = importlib.util.spec_from_file_location('frozen_indexer_runner', path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    assert not (H / 'window-plan.json').exists()
    assert not (H / 'final-draft.json').exists()
    p = load(H / 'draft.json')
    method = load(H / 'method-fixture.json')
    profile = load(H / 'profile-method-checks.json')
    assert method['passed'] and profile['passed'] and not method['GPU_used']
    assert len(method['negative_controls']) >= 200
    assert method['additional_trace_rejections'] == profile['rejecting_controls'] == 37
    assert method['complete_archive_roundtrip'] and method['stage_files'] == 14
    assert len(method['masked_executable_preflights']) == 2
    assert method['unchanged_owner_functions'] == 21
    assert method['main_exact_R407_two_binary_preflights']
    assert method['actual_four_query_launch_oracle_checked']
    assert method['all_other_geometry_oracle_checked']
    assert method['unchanged_indexer_selection_envelope']
    assert len(profile['actual_hash_bound_profiles']) == 6
    assert profile['baseline_geometry_repeat_verified']
    assert profile['new_four_query_model_launch_proven'] is False
    for name in ['method-thermal', 'profile-method-thermal']:
        assert load(H / name / 'result.json')['exit_code'] == 0
    for name, want in method['source_sha256'].items():
        assert sha(H / name) == want, name
    for name, want in p['current_source_sha256'].items():
        assert sha(R / name) == want, name
    for name, path in p['local_inputs'].items():
        assert sha(R / path) == p['staged_sha256'][name], name
    for key in ('base_preparation_receipt', 'base_acceptance_receipt'):
        entry = p[key]
        assert sha(R / entry['path']) == entry['sha256'], key
    preparation = load(R / p['base_preparation_receipt']['path'])
    assert preparation['passed']

    prior = E / 'r419-indexer-query-reuse4-component'
    base = load(prior / 'window-plan.json')
    proof = load(prior / 'verification.json')
    run = prior / base['label']
    assert proof['passed'] and proof['external_passed'] and proof['full_array_CPU_replay']
    assert proof['actual_launch_exit'] == 0 and proof['artifact_hashes_verified'] == 29
    assert sha(run / 'strong-closure.json') == proof['strong_sha256']
    assert sha(run / 'release.json') == proof['release_sha256']
    assert load(run / 'strong-closure.json')['passed']
    release = load(run / 'release.json')
    assert release['passed'] and release['strong_closure_sha256'] == proof['strong_sha256']
    external = load(prior / 'external-check.json')
    assert external['passed'] and len(external['scans']) == 2
    decision = R / p['base_acceptance_receipt']['path']
    result = load(decision)
    assert result['passed'] and result['verification'] == proof
    assert result['accept_shared_model_preparation']
    p.update(method_only_draft=False, predecessor_R419_closed_verified=True,
             source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
             predecessor_decision_receipt=dict(path=str(decision.relative_to(R)), sha256=sha(decision)))
    p.pop('pending_predecessor_label')
    p.pop('predecessor_requires_completed_R419')

    # Read only small receipts, installed profiler identity and model metadata.
    code = '''from pathlib import Path
import hashlib,json,signal,shutil
signal.alarm(25)
p=PLAN
raw=Path(p['registry_path']).read_bytes();tail=json.loads(raw.splitlines()[-1]);receipt=Path(tail['receipt']);s=Path(p['model_path']).stat()
print(json.dumps(dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),registry_sha256=hashlib.sha256(raw).hexdigest(),tail=tail,strong_sha256=hashlib.sha256((receipt.parent/'strong-closure.json').read_bytes()).hexdigest(),release_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),kfd=[q.name for q in Path('/sys/class/kfd/kfd/proc').iterdir()],model_stat=dict(device=s.st_dev,inode=s.st_ino,bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns),memory_available_kib=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')),profiler_sha256=hashlib.sha256(Path(p['profiler_path']).read_bytes()).hexdigest(),disk_free_bytes=shutil.disk_usage(str(receipt.parent)).free)))
'''.replace('PLAN', repr(p))
    ssh = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
           '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -']

    def lookup(name, script):
        call = subprocess.run(ssh, input=script, text=True, capture_output=True, timeout=40)
        with (H / (name + '.json')).open('x') as stream:
            json.dump(dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                           actual_exit_code=call.returncode, stdout=call.stdout,
                           stderr=call.stderr), stream, indent=2)
        assert call.returncode == 0, call.stderr
        return json.loads(call.stdout)

    live = lookup('freeze-lookup', code)
    assert live['boot_id'] == p['boot_id'] and not live['kfd']
    assert live['tail']['event'] == 'window_release' and live['tail']['label'] == base['label']
    assert live['release_sha256'] == proof['release_sha256'] == live['tail']['receipt_sha256']
    assert live['strong_sha256'] == proof['strong_sha256'] == live['tail']['strong_closure_sha256']
    assert live['model_stat'] == p['model_assets']['qwen']['stat']
    assert live['profiler_sha256'] == p['profiler_sha256']
    assert live['memory_available_kib'] >= p['min_memory_available_kib']
    assert live['disk_free_bytes'] >= 16 * 1024**3
    p.update(previous_registry_event=live['tail'], previous_registry_sha256=live['registry_sha256'],
             previous_strong_sha256=live['strong_sha256'], previous_release_sha256=live['release_sha256'])
    source = (H / 'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
    script = source + '\nsignal.alarm(25)\np=' + repr(p) + "\nprint(json.dumps(dict(passed=True,registry_sha256=digest(precheck(p)),sensors=thermal(p['cpu_limit_mc']),storage=inspect(p))))\n"
    gate = lookup('freeze-live-gates', script)
    assert gate['passed'] and gate['registry_sha256'] == p['previous_registry_sha256']
    assert gate['storage'] == p['expected_source_storage']
    (H / 'freeze-live.json').write_text(json.dumps(live, indent=2) + '\n')
    module(H / 'window-runner.py').validate_scope(p, H / 'not-created')
    p['scope_source_sha256'] = {str(f.relative_to(R)): sha(f) for f in H.glob('*.py')}
    p['qualification'].update(CPU_rejection_controls=len(method['negative_controls']),
        trace_rejection_controls=profile['rejecting_controls'],
        method_fixture_sha256=sha(H / 'method-fixture.json'),
        profile_method_sha256=sha(H / 'profile-method-checks.json'),
        preparation='R406 selected normal two-query reference versus R420 normal four-query candidate. CPU receiver/reviewer/trace checks pass; actual full-model launch and performance remain unverified.')
    raw = (json.dumps(p, sort_keys=True, indent=2) + '\n').encode()
    for name in ('final-draft.json', 'window-plan.json'):
        with (H / name).open('xb') as stream:
            stream.write(raw)
    digest = hashlib.sha256(raw).hexdigest()
    with (H / 'window-plan.sha256').open('x') as stream:
        stream.write(digest + '\n')
    print(json.dumps(dict(label=p['label'], plan_sha256=digest, GPU_admitted=False,
                         predecessor=base['label'], frontiers=774, measured_frontiers=512)), flush=True)


if __name__ == '__main__':
    main()
