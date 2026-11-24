# SPDX-License-Identifier: MIT
"""Freeze the full IQ2 address scope after R586 closure and fresh read-only state."""
import hashlib,importlib.util,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'r586-ssm-q8-buffer-normal8k'
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def local_ready():
 p,c=read(H/'method-draft.json'),read(H/'method-checks.json')
 assert c['passed']and c['CPU_only']and not c['GPU_used']and not c['admission']
 assert c['plan_sha256']==sha(H/'method-draft.json')and len(c['negative_controls'])>=70
 for key in ['complete_archive_roundtrip','all_nine_nested_scopes_and_alias_hashes_checked','original_nested_case_and_complete_oracles_byte_exact','main_ownership_normalized_exact','actual_nonzero_child_exit_preserved','external_checker_scope_path_bound','review_deadline_uses_frozen_value']:assert c[key],key
 assert len(c['unchanged_owned_helpers'])>=19
 t=read(H/'method-thermal/result.json');assert t['child_exit_code']==t['exit_code']==0 and t['reason']is None
 for name,digest in c['source_sha256'].items():assert sha(H/name)==digest,name
 for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:assert p[key]==sha(H/name),name
 for name,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][name]and(R/path).stat().st_size==p['staged_sizes'][name],name
 for name,digest in p['source_sha256'].items():assert sha(R/name)==digest,name
 assert p['predecessor_pending_plan_sha256']==sha(P/'window-plan.json')
 assert sha(R/'docs/development/validation/qwen-iq2-weight-address-qualifier-2026-10-29.json')==p['prior_CPU_static_preparation_sha256']
 return p

def closed_predecessor(p):
 prior,v=read(P/'window-plan.json'),read(P/'verification.json')
 e=read(P/v['external_record']);driver=read(P/'actual-window-driver-result.json')
 s,r=read(P/prior['label']/'strong-closure.json'),read(P/prior['label']/'release.json')
 assert v['passed']and e['passed']and v['external_passed']and s['passed']and r['passed']
 assert driver['actual_child_exit_code']==v['actual_launch_exit']==0 and not driver['timeout']and driver['error']is None
 assert len(e['scans'])==2 and all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in e['scans'])
 assert s['plan_sha256']==r['plan_sha256']==sha(P/'window-plan.json')
 assert sha(P/prior['label']/'strong-closure.json')==v['strong_sha256']==r['strong_closure_sha256']
 assert sha(P/prior['label']/'release.json')==v['release_sha256']==e['release_sha256']
 assert not r['future_grant']and r['lease_policy']=='owner-waived-five-fds'
 replay=read(P/'independent-exact-CPU-replay.json');assert replay['passed']and replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
 assert replay['artifact_hashes_verified']==v['artifact_hashes_verified']==len(s['artifact_hashes'])==148
 for name,digest in s['artifact_hashes'].items():
  file=R/prior['local_inputs'][name]if name in ['qwen-control','qwen-candidate']else P/prior['label']/name
  assert sha(file)==digest,name
 assert p['predecessor_pending']==prior['label']
 return prior,v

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
    assert live['disk_free_bytes'] >= plan['min_storage_free_bytes']
    assert live['installed_files']==plan['installed_files'] and live['profiler_exit']==0
    assert live['CPU_mC'] and all(-20000 < value <= plan['cpu_limit_mc'] for value in live['CPU_mC'])

def main():
    assert not (H / 'window-plan.json').exists()
    plan = local_ready()
    prior, verified = closed_predecessor(plan)
    code=(H/'lookup-source.py').read_text()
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
        source_has_frozen_uncommitted_qualification_updates=True, live_state_verified_for_new_scope=True,
        analysis_source_sha256={str(path.relative_to(R)):sha(path) for path in H.glob('*.py')})
    spec = importlib.util.spec_from_file_location('reuse4_scope', H / 'window-runner.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.validate_scope(plan)
    raw = (json.dumps(plan, sort_keys=True, indent=2) + '\n').encode()
    with (H / 'window-plan.json').open('xb') as stream:
        stream.write(raw)
    digest = hashlib.sha256(raw).hexdigest()
    with (H / 'window-plan.sha256').open('x') as stream:
        stream.write(digest + '\n')
    print(json.dumps(dict(label=plan['label'], plan_sha256=digest, GPU_started=False,
                         predecessor_release_verified=True, cases=plan['cases'])))

if __name__=='__main__':main()
