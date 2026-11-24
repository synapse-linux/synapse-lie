# SPDX-License-Identifier: MIT
"""Publish distinct original1+18 results only after actual verified retirement."""
import argparse
import csv
import datetime
import importlib.util
import io
import json
import math
from pathlib import Path

import mini_continuation_retirement as retirement

R=Path(__file__).resolve().parents[2]
read=retirement.read
sha=retirement.sha


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def seconds(value):
    assert type(value)in(int,float)and math.isfinite(value)and value>=0
    return value


def task_row(row,label):
    reward=row['rewards'].get('reward')
    if reward is not None:assert type(reward)in(int,float)and math.isfinite(reward)
    exception=row['exception'];kind=exception.get('exception_type')if exception else None
    assert kind is None or(type(kind)is str and len(kind)<=128 and all(c.isalnum()or c in'._'for c in kind))
    assert type(row['passed'])is bool and row['passed']is(reward==1 and exception is None)
    value=dict(task=row['task'],window=label,passed=row['passed'],reward=reward,exception_type=kind,
        task_wall_seconds=seconds(row['task_wall_seconds']),command_wall_seconds=seconds(row['command_wall_seconds']),
        original_runner_exit_code=row['actual_runner_exit_code'],native_receipt_sha256=row['original_receipt_sha256'])
    assert type(value['original_runner_exit_code'])is int
    value['reasoning_tokens']=row['reasoning_tokens']
    for source,target in (('mtp_drafted_tokens','MTP_drafted_tokens'),('mtp_accepted_tokens','MTP_accepted_tokens')):
        value[target]=row['MTP'][source]
    assert all(type(value[k])is int and value[k]>=0 for k in ('reasoning_tokens','MTP_drafted_tokens','MTP_accepted_tokens'))
    for phase,short in (('prefill','PP'),('decode','TG')):
        values=row['phase_deltas'][phase]
        for key in('calls','tokens','duration_ns','failed_calls'):
            assert type(values[key])is int and values[key]>=0
        assert values['failed_calls']<=values['calls']
        rate=values['tokens']*1e9/values['duration_ns']if values['duration_ns']else None
        assert values['tokens']==0 or values['duration_ns']>0
        assert rate==row[short+'_tps']
        value[short+'_observed_core_tps']=rate
        value[short+'_failed_calls']=values['failed_calls']
        value[short+'_contains_no_failed_calls']=values['failed_calls']==0
    return value


def assemble(first,tail,binding):
    combined=binding['combined_original_Mini']
    assert type(first['completed'])is int and type(first['requested'])is int and first['requested']==19
    assert all(type(tail[k])is int for k in('requested','completed'))
    assert first['completed']==len(first['tasks'])==1 and first['complete']is False
    assert tail['requested']==tail['completed']==len(tail['tasks'])==18 and tail['complete']is True
    assert first['original_operational_passed']is False and tail['original_operational_passed']is True
    assert combined['single_continuous_19_task_run']is False and combined['process_scopes']==2
    assert combined['original_first_operational_review_passed']is False
    assert combined['continuation_operational_review_passed']is True
    assert combined['all_original_operational_reviews_passed']is False
    rows=[]
    for label,summary in ((retirement.FIRST_LABEL,first),(retirement.LABEL,tail)):
        for row in summary['tasks']:
            value=task_row(row,label)
            rows.append(value)
    assert [r['task']for r in rows]==combined['original_order']
    assert len(rows)==len({r['task']for r in rows})==19
    assert rows[0]['task']==retirement.FIRST_TASK and rows[0]['passed']is False
    assert rows[0]['exception_type']=='AgentTimeoutError'
    passes=sum(r['passed']for r in rows);exceptions=sum(r['exception_type']is not None for r in rows)
    assert passes==combined['reward_one']and exceptions==combined['exceptions']
    return dict(schema='lie.original-mini-distinct-coverage.v1',complete_original_task_coverage=True,
        distinct_original_tasks=19,process_scopes=2,single_continuous_19_task_run=False,
        reward_one=passes,exceptions=exceptions,all_tasks_passed=False,
        original_first_operational_review_passed=False,continuation_operational_review_passed=True,
        all_original_operational_reviews_passed=False,first_task_retried=False,tasks=rows,
        timing_scope='Native task and CLI wall; core rates on variable agent workloads are not fixed PP2048/corpus-walk benchmarks. Failed/cancelled calls stay visible.',
        raw_text_exported=False,raw_token_ID_values_exported=False,quality_promoted=False,new_GPU_work=False,future_grant=False)


def prepare(directory):
    directory=Path(directory)
    binding=retirement.bind_collected(directory)
    first_directory=directory.parent/retirement.FIRST_LABEL
    plan=read(directory/'window-plan.json')
    controls=read(directory/'host-controls.json')
    assert sha(directory/'host-controls.json')==plan['local_validation']['host-controls.json']
    assert sha(directory/'make-summary.py')==controls['source_sha256']['make-summary.py']
    assert sha(directory/'trial_result.py')==plan['staged_sha256']['trial_result.py']
    phase_reader=load('frozen_original_phase_delta_reader',directory/'make-summary.py')
    native_reader=load('frozen_original_native_trial_reader',directory/'trial_result.py')
    summaries=[]
    for folder,count in ((first_directory,1),(directory,18)):
        p=read(folder/'window-plan.json');root=folder/p['label'];summary=read(folder/'task-summary.json')
        session=read(root/'q2/session.json')
        assert summary['plan_sha256']==sha(folder/'window-plan.json')
        assert len(summary['tasks'])==count
        if count==1:assert sha(folder/'task-summary.json')==plan['continuation']['previous_summary_sha256']
        for index,(row,job)in enumerate(zip(summary['tasks'],p['evaluation']['jobs'][:count])):
            assert row['task']==job['task']
            native=native_reader.result(root/'q2/benchmark/jobs'/job['job_name'],job['task'])
            assert row['passed']is native['passed']and row['rewards']==native['rewards']and row['exception']==native['exception_info']
            assert row['original_receipt_sha256']==native['result_sha256']
            a,b=map(datetime.datetime.fromisoformat,(native['started_at'],native['finished_at']))
            assert row['task_wall_seconds']==(b-a).total_seconds()
            command=next(c for c in session['commands']if c['name']=='runner-'+str(index+1).zfill(2))
            assert row['actual_runner_exit_code']==command['actual_exit_code']
            assert row['command_wall_seconds']==command['wall_seconds']
            before,after=[read(root/'q2'/(job['task']+'-'+s+'.json'))for s in('before','after')]
            assert row['phase_deltas']==phase_reader.phase_deltas(before,after)
        summaries.append(summary)
    report=assemble(*summaries,binding)
    report['source_receipts']=dict(first_plan_sha256=retirement.FIRST_PLAN_SHA256,continuation_plan_sha256=retirement.PLAN_SHA256,
        first_summary_sha256=sha(first_directory/'task-summary.json'),continuation_summary_sha256=sha(directory/'task-summary.json'),
        final_strong_sha256=binding['strong_sha256'],final_release_sha256=binding['release_sha256'])
    report['reporter_source_sha256']=sha(Path(__file__))
    return report


def publish(directory):
    directory=Path(directory)
    report=prepare(directory)
    encoded=(json.dumps(report,indent=2,allow_nan=False)+'\n').encode()
    table=io.StringIO();writer=csv.DictWriter(table,fieldnames=list(report['tasks'][0]),lineterminator='\n')
    writer.writeheader();writer.writerows(report['tasks'])
    outputs={directory/'combined-native-results.json':encoded,directory/'combined-native-results.csv':table.getvalue().encode()}
    assert not any(path.exists()for path in outputs),'Never overwrite original qualified publication'
    for path,raw in outputs.items():
        with path.open('xb')as target:target.write(raw)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('evidence_directory',type=Path)
    args=parser.parse_args();directory=args.evidence_directory.resolve()
    assert directory.name==retirement.LABEL and directory.is_relative_to((R/'evidence').resolve())
    try:report=publish(directory)
    except retirement.NotReady:
        print(json.dumps(dict(state='WAITING_FOR_ACTUAL_ORIGINAL_MINI_COLLECTION',complete_report_published=False,new_GPU_work=False)))
        return 75
    print(json.dumps({k:report[k]for k in('distinct_original_tasks','process_scopes','reward_one','exceptions','single_continuous_19_task_run')}))
    return 0


if __name__=='__main__':raise SystemExit(main())
