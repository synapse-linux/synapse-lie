# SPDX-License-Identifier: MIT
"""Bind this bounded model comparison to the actual closed R651 predecessor."""
import hashlib,importlib.util,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'r651-ssm-grid4-fixed-component'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def local_ready():
    p=read(H/'method-draft.json');c=read(H/'method-checks.json')
    assert c['passed'] and c['CPU_only'] and not c['GPU_used'] and c['actual_nonzero_child_exit_preserved']
    assert c['plan_sha256']==sha(H/'method-draft.json') and len(c['negative_controls'])>=208
    assert c['owned_helpers_and_main_flow_preserved'] and len(c['unchanged_owned_helpers'])==24
    assert read(H/'method-thermal/result.json')['exit_code']==0
    for name,want in c['source_sha256'].items():assert sha(H/name)==want,name
    for name,path in p['local_inputs'].items():
        assert sha(R/path)==p['staged_sha256'][name] and (R/path).stat().st_size==p['staged_sizes'][name],name
    for path,want in p['source_sha256'].items():assert sha(R/path)==want,path
    for k,n in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:assert p[k]==sha(H/n)
    assert sha(H/'build-receipt.json')==p['build_receipt_sha256']
    assert p['normal_HC_panel_preserved_both'] and p['HC_mirror_bytes_both']==629145600
    assert p['lease_policy']=='owner-waived-five-fds' and p['leases']==[] and p['ports']==[]
    return p
def closed_predecessor(p):
    q=read(P/'window-plan.json');v=read(P/'verification.json');root=P/q['label']
    s=read(root/'strong-closure.json');release=read(root/'release.json');ext=read(P/'external-check.json')
    replay=read(P/'remote-full-array-replay.json')
    assert read(P/'publication-verification.json')['passed'] and read(P/'handoff-verification.json')['passed']
    assert v['passed'] and v['actual_launch_exit']==0 and v['full_array_CPU_replay'] and ext['passed']
    assert s['passed'] and s['independent_review_exit_code']==0 and release['passed'] and not release['future_grant']
    assert s['plan_sha256']==release['plan_sha256']==sha(P/'window-plan.json')==p['predecessor_pending_plan_sha256']
    assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==v['release_sha256']==ext['release_sha256']
    assert len(ext['scans'])==2 and all(not x['kfd'] and not x['owned_pids'] and not any(x['groups'].values()) for x in ext['scans'])
    assert replay['passed'] and replay['GPU_used'] is False and replay['identical_to_frozen_review']
    assert replay['artifact_hashes_verified']==s['artifact_hashes'] and len(s['artifact_hashes'])==32
    checked=0
    for n,want in s['artifact_hashes'].items():
        if n=='numerical/arrays.bin.gz':continue # exact remote replay is separately bound above
        source=R/q['local_inputs'][n] if n in q['local_inputs'] else root/n
        assert sha(source)==want,n;checked+=1
    assert checked==31 and p['predecessor_pending']==q['label']
    return q,v
def accept_live(p,q,v,live):
    assert live['boot_id']==p['boot_id'] and not live['kfd']
    tail=live['tail']
    assert tail['event']=='window_release' and tail['boot_id']==p['boot_id'] and tail['label']==q['label']
    assert tail['receipt_sha256']==live['release_sha256']==v['release_sha256']
    assert tail['strong_closure_sha256']==live['strong_sha256']==v['strong_sha256']
    assert tail['receipt']=='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+q['label']+'/release.json'
    assert tail['future_grant'] is False and live['model_stat']==p['model_assets']['qwen']['stat']
    assert live['storage']==p['expected_source_storage']
    assert live['memory_available_kib']>=p['min_memory_available_kib'] and live['disk_free_bytes']>=p['min_disk_free_bytes']
    assert live['CPU_mC'] and all(-20000<x<=p['cpu_limit_mc'] for x in live['CPU_mC'])
    assert live['profiler_sha256']==p['profiler_sha256']
    assert live['installed_files']=={x['path']:x['sha256'] for x in p['installed_files']}
def main():
    assert not (H/'window-plan.json').exists()
    p=local_ready();q,v=closed_predecessor(p)
    assert read(H/'freeze-checks.json')['passed']
    source=(H/'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
    code=source+'\nsignal.alarm(30)\np='+repr(p)+'''
raw=Path(p['registry_path']).read_bytes();tail=json.loads(raw.splitlines()[-1]);receipt=Path(tail['receipt'])
p['previous_registry_sha256']=digest(raw);p['previous_registry_event']=tail
precheck(p)
cpu=[int(t.read_text()) for d in Path('/sys/class/hwmon').glob('hwmon*') if (d/'name').exists() and (d/'name').read_text().strip()=='k10temp' for t in d.glob('temp*_input')]
print(json.dumps(dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),registry_sha256=digest(raw),tail=tail,strong_sha256=sha_file(receipt.parent/'strong-closure.json'),release_sha256=sha_file(receipt),kfd=kfd(),model_stat=stat(p['model_path']),memory_available_kib=next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')),disk_free_bytes=shutil.disk_usage(receipt.parent).free,CPU_mC=cpu,profiler_sha256=sha_file(p['profiler_path']),installed_files={x['path']:sha_file(x['path']) for x in p['installed_files']},storage=inspect(p))))
'''
    argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -']
    r=subprocess.run(argv,input=code,text=True,capture_output=True,timeout=45)
    (H/'freeze-lookup.json').write_text(json.dumps(dict(actual_exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr),indent=2)+'\n')
    assert r.returncode==0,r.stderr
    live=json.loads(r.stdout);accept_live(p,q,v,live)
    (H/'freeze-live.json').write_text(json.dumps(live,indent=2)+'\n')
    p.pop('predecessor_pending');p.pop('predecessor_pending_plan_sha256')
    p.update(method_only_draft=False,previous_registry_event=live['tail'],previous_registry_sha256=live['registry_sha256'],
        predecessor=dict(label=q['label'],plan_sha256=sha(P/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],actual_exit_code=0,workload_passed=True,independent_retirement_verified=True),
        method_checks_sha256=sha(H/'method-checks.json'),predecessor_local_metadata_reverified=31,
        predecessor_remote_raw_archive_replay_receipt_sha256=sha(P/'remote-full-array-replay.json'),
        analysis_source_sha256={str(x.relative_to(R)):sha(x) for x in H.glob('*.py')})
    spec=importlib.util.spec_from_file_location('keeper',H/'window-runner.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.validate_scope(p,H/'not-created')
    raw=(json.dumps(p,sort_keys=True,indent=2)+'\n').encode()
    (H/'window-plan.json').write_bytes(raw);(H/'window-plan.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    print(json.dumps(dict(frozen=True,plan_sha256=hashlib.sha256(raw).hexdigest(),GPU_started=False,cases=p['cases'])))
if __name__=='__main__':main()
