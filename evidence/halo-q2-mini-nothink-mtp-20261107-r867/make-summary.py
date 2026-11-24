# SPDX-License-Identifier: MIT
"""Publish original Mini task verdicts and independently recomputed phase rates."""
import csv
import datetime
import hashlib
import json
from pathlib import Path
import sys

H=Path(__file__).resolve().parent


def sha(path):
    with path.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()


def read(path):return json.loads(path.read_bytes())


def phase_deltas(before,after):
    result={}
    for phase in ('prefill','decode'):
        result[phase]={}
        for key in ('calls','tokens','duration_ns','failed_calls'):
            a,b=before['throughput'][phase][key],after['throughput'][phase][key]
            if type(a)is not int or type(b)is not int or a<0 or b<a:
                raise ValueError('Invalid/nonmonotonic phase counter: '+phase+'/'+key)
            result[phase][key]=b-a
        row=result[phase]
        if row['tokens']and not row['duration_ns']:raise ValueError('Tokens without measured phase time')
        row['tokens_per_second']=row['tokens']*1e9/row['duration_ns']if row['duration_ns']else None
    return result


def main():
    plan=read(H/'window-plan.json');verified=read(H/'collection-verification.json')
    assert verified['passed']and verified['inventory_verified']and verified['external_passed']
    root=H/plan['label'];strong=read(root/'strong-closure.json')
    assert sha(root/'strong-closure.json')==verified['strong_sha256']
    assert sha(root/'release.json')==verified['release_sha256']
    assert sha(root/'plan.json')==verified['plan_sha256']==sha(H/'window-plan.json')
    # Import only the exact already-frozen trial reader, never change Harbor.
    assert sha(H/'trial_result.py')==plan['staged_sha256']['trial_result.py']
    sys.path.insert(0,str(H))
    from trial_result import result
    session=read(root/'q2/session.json');tasks=[];missing=[]
    for index,job in enumerate(plan['evaluation']['jobs']):
        directory=root/'q2/benchmark/jobs'/job['job_name']
        receipts=list(directory.glob('*__*/result.json'))
        assert len(receipts)<=1,'Unexpected extra attempt or trial receipt'
        if not receipts or not read(receipts[0]).get('finished_at'):
            missing.append(job['task']);continue
        value=result(directory,job['task'])
        command=next(c for c in session['commands']if c['name']=='runner-'+str(index+1).zfill(2))
        assert 'actual_exit_code'in command
        record=read(root/'q2/task-metrics'/(job['task']+'-audit.json'))
        assert value['result_sha256']==record['task_receipt_sha256']
        before=read(root/'q2'/(job['task']+'-before.json'))
        after=read(root/'q2'/(job['task']+'-after.json'))
        delta=phase_deltas(before,after);assert delta==record['canonical_phase_deltas']
        a,b=map(datetime.datetime.fromisoformat,(value['started_at'],value['finished_at']))
        seconds=(b-a).total_seconds();assert seconds>=0 and seconds==record['task_wall_seconds']
        task=dict(task=job['task'],passed=value['passed'],rewards=value['rewards'],exception=value['exception_info'],
            task_wall_seconds=seconds,command_wall_seconds=command['wall_seconds'],
            actual_runner_exit_code=command['actual_exit_code'],PP_tps=delta['prefill']['tokens_per_second'],
            TG_tps=delta['decode']['tokens_per_second'],MTP=record['mtp'],reasoning_tokens=record['reasoning_tokens'],
            phase_deltas=delta,original_receipt_sha256=value['result_sha256'],
            scheduler_counter_deltas={key:after['scheduler'][key]-before['scheduler'][key]
                for key in ('completed','cancelled','failed','output_validation_errors')},
            token_loops_before=before.get('token_loops'),token_loops_after=after.get('token_loops'))
        tasks.append(task)
    assert len(tasks)+len(missing)==19
    for name,digest in strong['artifact_hashes'].items():
        source=H.parents[1]/plan['local_inputs'][name]if name=='synapse-lie-server'else root/name
        assert sha(source)==digest,name
    summary=dict(schema='lie.original-mini-summary.v1',plan_sha256=verified['plan_sha256'],
        requested=19,completed=len(tasks),missing_or_unfinished=missing,
        reward_one=sum(t['passed']for t in tasks),exceptions=sum(t['exception']is not None for t in tasks),
        complete=len(tasks)==19,all_tasks_passed=len(tasks)==19 and all(t['passed']for t in tasks),tasks=tasks,
        original_operational_passed=verified['original_operational_passed'],
        thinking='off',MTP='embedded',harness_changed=False,new_GPU_work=False,
        timing_scope='Harbor task wall time and whole original CLI duration are separate from canonical shared-core PP/TG; MTP drafts are not generated output tokens.')
    with(H/'task-summary.json').open('x')as output:json.dump(summary,output,indent=2);output.write('\n')
    with(H/'task-summary.csv').open('x',newline='')as output:
        keys=['task','passed','task_wall_seconds','command_wall_seconds','actual_runner_exit_code','PP_tps','TG_tps','reasoning_tokens']
        writer=csv.DictWriter(output,fieldnames=keys,extrasaction='ignore',lineterminator='\n')
        writer.writeheader();writer.writerows(tasks)
    print(json.dumps({k:v for k,v in summary.items()if k!='tasks'}))


if __name__=='__main__':main()
