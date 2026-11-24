# SPDX-License-Identifier: MIT
"""Compare qualified Mini inputs and historical outcomes; export counts/hashes only."""
import datetime
import hashlib
import json
from pathlib import Path
import sys

H=Path(__file__).resolve().parent
R=H.parents[1]
E=R/'evidence/q2-ar-prefill-recovery-20261019'
OLD=H.parent/'halo-q2-mini-nothink-mtp-20261107-r871'
FIRST=H.parent/'halo-q2-mini-nothink-mtp-20261108-r891'
sys.path.insert(0,str(R/'tools/qualification'))
from mini_trajectory_audit import summarize

read=lambda p:json.loads(p.read_bytes())


def sha(path):
    with path.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()


def bounded(path):
    assert path.is_file()and not path.is_symlink()and path.stat().st_size<=32*1024**2
    return read(path)


def main():
    previous,first,current=[read(h/'window-plan.json')for h in (OLD,FIRST,H)]
    assert sha(OLD/'window-plan.json')=='b21e1f71b6b86f8f4114dacf2782bf5dc7a15969c78eef4d0d219c7b1d9c2a9b'
    assert sha(FIRST/'window-plan.json')=='305b487836e28e86d951b23e07f36ed8bdc3651b10f62774a13e38416c612b26'
    assert sha(H/'window-plan.json')=='201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
    old_verification=read(OLD/'collection-verification.json')
    assert old_verification['passed']and old_verification['inventory_verified']and old_verification['external_passed']
    equal=[]
    for key in ('server_arguments','inference_profile','admission_request','admission_cache_reuse_steps',
                'benchmark_source','benchmark_source_manifest','harbor_original_sources','harbor_executable_sha256','model_assets'):
        assert previous[key]==first[key]==current[key],key
        equal.append(key)
    builds=[E/'r866-mini-context-server-build/lie-mini-context-server-build-20261107-r866',
            E/'r886-q8-weight-hint-normal-build-retry/lie-q8-weight-hint-normal-build-20261108-r886']
    workspaces=[p/'workspace'for p in builds]
    receipts=[read(w/'build/build-receipt.json')for w in workspaces]
    strongs=[read(p/'strong-closure.json')for p in builds]
    for plan,root,workspace,receipt,strong in zip((previous,current),builds,workspaces,receipts,strongs):
        assert receipt['passed']is True and strong['passed']is True
        assert sha(workspace/'build/build-receipt.json')==plan['server_build_proof_sha256']
        binary=R/plan['local_inputs']['synapse-lie-server']
        assert sha(binary)==plan['server_sha256']
        assert strong['artifact_hashes'][str(binary.relative_to(root))]==plan['server_sha256']
    oldw,neww=workspaces
    same=[];different=[]
    for directory in ('src','include'):
        for path in (oldw/directory).rglob('*'):
            if not path.is_file():continue
            assert not path.is_symlink()
            name=str(path.relative_to(oldw));other=neww/name
            assert other.is_file()and not other.is_symlink(),name
            assert sha(path)==strongs[0]['artifact_hashes']['workspace/'+name]
            assert sha(other)==strongs[1]['artifact_hashes']['workspace/'+name]==receipts[1]['source_sha256'][name]
            (same if sha(path)==sha(other)else different).append(name)
    assert len(same)==550 and different==['include/lie/qwen_matrix.h']
    old_object=oldw/'build/response.c.o'
    build_plan=read(builds[1]/'plan.json')
    pins=[p for p in build_plan['installed_files']if p['path'].endswith('/lie-mini-context-server-build-20261107-r866/workspace/build/response.c.o')]
    assert len(pins)==1
    pin=pins[0]
    assert sha(old_object)==pin['sha256']==strongs[0]['artifact_hashes']['workspace/build/response.c.o']
    assert old_object.stat().st_size==pin['bytes']==16000
    assert pin['path']in receipts[1]['link_commands']['server']['argv']
    assert receipts[1]['HTTP_fix_preserved']is True
    old_summary=read(OLD/'task-summary.json')
    historical=[]
    for row in old_summary['tasks'][:2]:
        task=row['task'];directory=OLD/previous['label']/'q2/benchmark/jobs'
        paths=list(directory.glob('*'+task+'/*__*/agent/trajectory.json'))
        assert len(paths)==1
        trajectory_path=paths[0]
        assert sha(trajectory_path)==read(OLD/previous['label']/'strong-closure.json')['artifact_hashes'][str(trajectory_path.relative_to(OLD/previous['label']))]
        results=list(directory.glob('*'+task+'/*__*/result.json'))
        assert len(results)==1 and sha(results[0])==row['original_receipt_sha256']
        raw=bounded(results[0])
        assert raw['task_name']in(task,'terminal-bench/'+task)and raw.get('finished_at')
        reward=(raw.get('verifier_result')or{}).get('rewards')or{}
        assert row['passed']is(reward.get('reward')==1 and raw.get('exception_info')is None)
        assert row['exception']==raw.get('exception_info')
        started,finished=map(datetime.datetime.fromisoformat,(raw['started_at'],raw['finished_at']))
        assert (finished-started).total_seconds()==row['task_wall_seconds']
        assert sha(results[0])==read(OLD/previous['label']/'strong-closure.json')['artifact_hashes'][str(results[0].relative_to(OLD/previous['label']))]
        trajectory=summarize(bounded(trajectory_path))
        historical.append(dict(task=task,passed=row['passed'],task_wall_seconds=row['task_wall_seconds'],
            exception_type=(row.get('exception')or{}).get('exception_type'),
            phase_failed_calls={p:v['failed_calls']for p,v in row['phase_deltas'].items()},
            native_result_sha256=sha(results[0]),native_trajectory_sha256=sha(trajectory_path),native_trajectory_counts=trajectory))
    result=dict(passed=True,scope='Read-only retained inputs/source/link custody and historical original task evidence',
        equal_configuration_fields=equal,old_server_sha256=previous['server_sha256'],current_server_sha256=current['server_sha256'],
        source_comparison=dict(identical_retained_src_include_files=550,changed_files=different,
            all_compared_bytes_bound_to_build_inventories=True,CPP_device_adapter_code_outside_scope=True,
            all_compiled_code_claimed_identical=False),
        exact_HTTP_response_fix_object=dict(bytes=pin['bytes'],sha256=pin['sha256'],old_build_artifact_hash_verified=True,
            current_build_installed_input_pin_verified=True,current_server_link_uses_same_pinned_object=True),
        historical_tasks=historical,current_first_task_timeout_preserved=True,
        source_sha256=sha(Path(__file__)),auditor_sha256=sha(R/'tools/qualification/mini_trajectory_audit.py'),
        build_proof_sha256=[sha(w/'build/build-receipt.json')for w in workspaces],
        original_summary_sha256=sha(OLD/'task-summary.json'),
        primary_cause_identified=False,current_task_verdict_inferred=False,performance_benchmark=False,
        model_payload_opened=False,GPU_used=False,remote_access=False,active_harness_changed=False,future_grant=False)
    with(H/'prior-mini-comparison-verified.json').open('x')as target:json.dump(result,target,indent=2);target.write('\n')
    print(json.dumps(dict(passed=True,matched_source_files=550,changed_files=different,
        HTTP_fix_pinned_in_actual_server_link=True,historical=[{k:t[k]for k in ('task','passed','task_wall_seconds','exception_type')}for t in historical],
        primary_cause_identified=False,GPU_used=False)))


if __name__=='__main__':main()
