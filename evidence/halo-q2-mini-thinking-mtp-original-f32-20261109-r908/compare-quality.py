# SPDX-License-Identifier: MIT
"""Compare collected native verdicts and anomalies; never export private text."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

H = Path(__file__).resolve().parent
R = H.parents[1]
REFERENCE = H.parent/'halo-q2-mini-thinking-mtp-20261108-r895'
METHODS = {
    'mini_trajectory_audit.py': 'a0c48baab9a8b9a16a4f0dcc2570911470246bf25785efa2b8c96e252b6a273a',
    'mini_periodic_fingerprints.py': '402c99cc33e831d689eafc75963f153f78415eef2bb8afb128519a8febb51ea6',
}
COUNTERS = {
    'scheduler': ('completed','cancelled','failed','output_validation_errors',
                  'reasoning_tokens','reasoning_only_stops','length_in_reasoning',
                  'length_in_answer','forced_reasoning_tokens'),
    'completions': ('retired_jobs','empty_open','empty_closed','empty_no_reasoning',
                    'stop_token_known','stop_token_unknown','whitespace_only'),
    'token_loops': ('detected_jobs','episodes','stopped_jobs','reasoning_episodes','answer_episodes'),
}


class NotReady(RuntimeError):
    pass


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def read(path):
    path=Path(path)
    assert path.is_file() and not path.is_symlink() and path.stat().st_size<=64*1024**2
    return json.loads(path.read_bytes())


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def counter_deltas(before,after):
    counters={}
    for owner,names in COUNTERS.items():
        counters[owner]={}
        for key in names:
            a,b=before[owner][key],after[owner][key]
            assert type(a)is type(b)is int and 0<=a<=b,(owner,key)
            counters[owner][key]=b-a
    return counters


def collected(directory):
    if not all((directory/n).exists()for n in ('collection-verification.json','task-summary.json')):
        raise NotReady('Original Mini has no terminal collected summary yet')
    plan=read(directory/'window-plan.json');root=directory/plan['label']
    assert plan['label']==directory.name and Path(plan['label']).name==plan['label']
    verified=read(directory/'collection-verification.json')
    assert verified['passed'] and verified['inventory_verified'] and verified['external_passed']
    assert sha(root/'plan.json')==sha(directory/'window-plan.json')==verified['plan_sha256']
    strong=read(root/'strong-closure.json');release=read(root/'release.json')
    assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==verified['release_sha256']
    external=read(root/'external-check.json')
    assert external['passed'] and external['model_metadata_unchanged']
    assert external['release_sha256']==verified['release_sha256']
    assert read(root/'external-check-exit.json')['actual_exit_code']==0
    assert external['owned_containers_remaining']==[] and external['container_query_exit']==0
    for scans in (strong['scans'],external['scans']):
        assert len(scans)==2
        for scan in scans:
            assert scan['kfd']==scan.get('owned_pids',[])==[] and not any(scan['groups'].values())
    for name,pin in strong['artifact_hashes'].items():
        relative=Path(name)
        assert not relative.is_absolute() and '..'not in relative.parts
        path=R/plan['local_inputs'][name]if name=='synapse-lie-server'else root/relative
        assert sha(path)==pin,name
    summary=read(directory/'task-summary.json')
    if not summary['complete'] or summary['completed']!=19:
        raise NotReady('Native task coverage is incomplete; no full-quality comparison')
    assert summary['requested']==len(summary['tasks'])==len(plan['evaluation']['jobs'])==19
    assert summary['plan_sha256']==verified['plan_sha256'] and not summary['harness_changed']
    return root,plan,strong,summary,verified


def rows(directory,methods):
    root,plan,strong,summary,verified=collected(directory)
    native=load('exact_native_reader_'+directory.name,directory/'trial_result.py')
    phases=load('exact_native_rates_'+directory.name,directory/'make-summary.py')
    audit,periods=methods;result=[]
    def owned(path):
        assert path.resolve().is_relative_to(root.resolve()) and not path.is_symlink()
        assert sha(path)==strong['artifact_hashes'][path.relative_to(root).as_posix()]
        return read(path)
    for job,entry in zip(plan['evaluation']['jobs'],summary['tasks'],strict=True):
        assert job['task']==entry['task']
        folder=root/'q2/benchmark/jobs'/job['job_name']
        value=native.result(folder,job['task'])
        assert entry['passed']is value['passed'] and entry['exception']==value['exception_info']
        assert entry['original_receipt_sha256']==value['result_sha256']
        before,after=(owned(root/'q2'/(job['task']+'-'+s+'.json'))for s in ('before','after'))
        assert phases.phase_deltas(before,after)==entry['phase_deltas']
        counters=counter_deltas(before,after)
        trajectories=list(folder.glob('*__*/agent/trajectory.json'))
        assert len(trajectories)<=1
        row=dict(task=job['task'],passed=value['passed'],exception_type=(value['exception_info']or{}).get('exception_type'),
            task_seconds=entry['task_wall_seconds'],command_seconds=entry['command_wall_seconds'],
            PP_tps=entry['PP_tps'],TG_tps=entry['TG_tps'],counters=counters,
            native_receipt_sha256=value['result_sha256'],primary_trajectory_available=bool(trajectories))
        if trajectories:
            trajectory=owned(trajectories[0]);details=audit.summarize(trajectory);keys=[]
            for step in trajectory['steps']:
                if step['source']!='agent':continue
                actions=[audit.fingerprint(dict(function=c.get('function_name'),arguments=c['arguments']))
                         for c in(step.get('tool_calls')or[])]
                feedback=[v['content']for v in(step.get('observation')or{}).get('results',[])]
                keys.append(audit.fingerprint(dict(message=step.get('message'),actions=actions,feedback=feedback)))
            row.update(agent_turns=details['agent_steps'],exact_distinct_roundtrips=len(set(keys)),
                strongest_exact_roundtrip_period=periods.periodic_runs(keys)['strongest_observed_period'],
                traceback_text_markers=details.get('observation_text_marker_occurrences',{}).get('traceback_marker',0))
        result.append(row)
    return result,plan,dict(plan_sha256=verified['plan_sha256'],strong_sha256=verified['strong_sha256'],
                            release_sha256=verified['release_sha256'],server_sha256=plan['server_sha256'])


def main():
    for name,pin in METHODS.items():assert sha(R/'tools/qualification'/name)==pin,name
    methods=tuple(load('unchanged_'+name[:-3],R/'tools/qualification'/name)for name in METHODS)
    current,plan,pins=rows(H,methods)
    old,reference,oldpins=rows(REFERENCE,methods)
    for key in ('server_arguments','model_assets','benchmark_source_manifest','harbor_original_sources',
                'harbor_executable_sha256','admission_request'):
        assert plan[key]==reference[key],key
    assert plan['evaluation']['selected_tasks']==reference['evaluation']['selected_tasks']
    assert pins['server_sha256']=='b6ffc38b0b84c50a16718b9e6fe21f667e300abb128164f7ccc03bf6802d4f41'
    assert pins['server_sha256']!=oldpins['server_sha256']
    paired=[]
    for a,b in zip(old,current,strict=True):
        assert a['task']==b['task']
        paired.append(dict(task=b['task'],reference_passed=a['passed'],original_F32_passed=b['passed'],
            reference_seconds=a['task_seconds'],original_F32_seconds=b['task_seconds'],
            reference_exception=a['exception_type'],original_F32_exception=b['exception_type']))
    totals={}
    for mode,selected in (('reference',old),('original_F32',current)):
        totals[mode]=dict(completed=len(selected),reward_one=sum(r['passed']for r in selected),
            exceptions=sum(r['exception_type']is not None for r in selected),
            exact_periodic_roundtrip_tasks=sum(r.get('strongest_exact_roundtrip_period')is not None for r in selected),
            counters={owner:{key:sum(r['counters'][owner][key]for r in selected)for key in names}
                      for owner,names in COUNTERS.items()})
    out=dict(schema='lie.original-mini-build-quality.v1',tasks=paired,totals=totals,
        reference_tasks=old,current_tasks=current,source_receipts=dict(reference=oldpins,current=pins),
        method_source_sha256=METHODS,reporter_source_sha256=sha(Path(__file__)),
        fixed_PP2048_performance_comparison=False,statistical_or_causal_quality_gain_proven=False,
        raw_private_text_exported=False,raw_token_ID_values_exported=False,raw_job_ID_values_exported=False,
        native_verdict_changed=False,new_GPU_work=False,future_grant=False)
    with(H/'original-F32-quality-comparison.json').open('x')as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    with(H/'original-F32-quality-comparison.csv').open('x',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]),lineterminator='\n');writer.writeheader();writer.writerows(paired)
    print(json.dumps(totals))


if __name__=='__main__':
    try:main()
    except NotReady as error:
        print(json.dumps(dict(waiting_for_native_19_task_collection=True,reason=str(error),new_GPU_work=False)))
        raise SystemExit(75)
