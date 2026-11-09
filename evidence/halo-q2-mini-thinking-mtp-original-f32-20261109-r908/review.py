# SPDX-License-Identifier: MIT
"""Review original task evidence without replacing any verifier outcome."""
import csv
import hashlib
import json
from pathlib import Path
import sys


def check(root,expected):
    raw=(root/'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==expected
    plan=json.loads(raw);session=json.loads((root/'q2/session.json').read_bytes())
    argv=session['server_argv']
    assert argv==[str(root/'synapse-lie-server'),*plan['server_arguments']]
    assert argv.count('--mtp')==1
    for flag,value in {'--thinking':'on','--prefill-chunk':'2048','--max-active':'1',
                       '--kv-cache-ram-mb':'auto','--context':'262144'}.items():
        assert argv.count(flag)==1 and argv[argv.index(flag)+1]==value
    assert '--model-mtp'not in argv
    with Path(argv[0]).open('rb')as source:
        assert hashlib.file_digest(source,'sha256').hexdigest()==plan['server_sha256']
    proof=json.loads((root/'q2/admission-proof.json').read_bytes())
    assert proof['passed'] and proof['actual_MTP_drafts'] and proof['thinking_enabled'] and proof['actual_reasoning_tokens']
    sys.path.insert(0,str(root))
    from trial_result import result
    import executor_outcomes
    tasks=[]
    for index,job in enumerate(plan['evaluation']['jobs']):
        directory=root/'q2/benchmark/jobs'/job['job_name']
        value=result(directory,job['task'])
        audit=json.loads((root/'q2/task-metrics'/(job['task']+'-audit.json')).read_bytes())
        assert value['result_sha256']==audit['task_receipt_sha256']
        command=next(c for c in session['commands']if c['name']=='runner-'+str(index+1).zfill(2))
        actual=command['argv'];assert actual[3]=='run'
        for flag,want in {'--attempts':'1','--concurrency':'1','--agent-timeout':'10800',
                          '--suite':'core19','--tier':'full','--task':job['task'],
                          '--job-name':job['job_name']}.items():
            assert actual.count(flag)==1 and actual[actual.index(flag)+1]==want
        assert Path(actual[2])==root/'q2/benchmark/terminal_bench.py'
        assert type(audit['reasoning_tokens'])is int and audit['reasoning_tokens']>=0
        if audit['generated_tokens']:
            assert audit['reasoning_tokens']>0,'Thinking not observed in an exercised original task'
        before=json.loads((root/'q2'/(job['task']+'-before.json')).read_bytes())
        after=json.loads((root/'q2'/(job['task']+'-after.json')).read_bytes())
        outcome=executor_outcomes.classify(before,after,value)
        assert session['task_results'][index]['executor_outcome']==outcome
        tasks.append(dict(task=job['task'],passed=value['passed'],rewards=value['rewards'],
            exception_info=value['exception_info'],runner_exit=command['actual_exit_code'],
            original_task_seconds=audit['task_wall_seconds'],command_seconds=command['wall_seconds'],
            prefill_tps=audit['canonical_phase_deltas']['prefill']['tokens_per_second'],
            decode_tps=audit['canonical_phase_deltas']['decode']['tokens_per_second'],
            reasoning_tokens=audit['reasoning_tokens'],
            mtp_drafted_tokens=audit['mtp']['mtp_drafted_tokens'],
            mtp_accepted_tokens=audit['mtp']['mtp_accepted_tokens'],
            result_sha256=value['result_sha256']))
    assert len(tasks)==19 and len(session['task_results'])==19 and session['actual_exit_code']==0
    for name,want in plan['benchmark_source_manifest']['files'].items():
        assert hashlib.sha256((root/'q2/benchmark'/name).read_bytes()).hexdigest()==want
    with (root/'task-times.csv').open('w',newline='')as output:
        keys=['task','passed','runner_exit','original_task_seconds','command_seconds','prefill_tps',
              'decode_tps','mtp_drafted_tokens','mtp_accepted_tokens']
        writer=csv.DictWriter(output,fieldnames=keys,extrasaction='ignore',lineterminator='\n')
        writer.writeheader();writer.writerows(tasks)
    return dict(passed=True,complete=True,attempted=19,requested=19,
        reward_one=sum(t['passed']for t in tasks),exceptions=sum(t['exception_info']is not None for t in tasks),
        all_tasks_passed=all(t['passed']for t in tasks),tasks=tasks,
        scope='Evidence review success is separate from original reward; no harness patches, retries or score changes.')


if __name__=='__main__':
    root=Path(sys.argv[1]);expected=sys.argv[2]
    out=dict(passed=False,plan_sha256=expected)
    try:out.update(check(root,expected))
    except BaseException as error:out['error']=repr(error)
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out,indent=2))
    raise SystemExit(0 if out['passed']else 1)
