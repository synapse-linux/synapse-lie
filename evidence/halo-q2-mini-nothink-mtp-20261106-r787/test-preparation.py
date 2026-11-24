# SPDX-License-Identifier: MIT
"""CPU-only refusal tests of the actual scope, task loop and result reviewer."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types

H=Path(__file__).resolve().parent
draft=json.loads((H/'plan-draft.json').read_bytes())


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


runner=load('mini_mtp_runner',H/'window-runner.py')
assert runner.validate(draft).name==draft['label']
refused=[]
for name,key,value in [('leases','leases',[1]),('future','future_grant',True),
    ('deadline','whole_seconds',999999),('CPU','cpu_limit_mc',101000),
    ('namespace','label','../foreign'),('schema','schema','wrong')]:
    bad=copy.deepcopy(draft);bad[key]=value
    try:runner.validate(bad)
    except ValueError:refused.append(name)
    else:raise AssertionError(name)
for name,key,value in [('concurrency','concurrency',2),('retry','attempts',2),
    ('agent_timeout','agent_timeout_seconds',40000),('stop_first','stop_at_first_failure',True)]:
    bad=copy.deepcopy(draft);bad['evaluation'][key]=value
    try:runner.validate(bad)
    except ValueError:refused.append(name)
    else:raise AssertionError(name)

source=(H/'session.py').read_text();tree=ast.parse(source)
loop=next(node for node in ast.walk(tree)if isinstance(node,ast.For)and ast.unparse(node.iter)=="enumerate(plan['evaluation']['jobs'])")
code=compile(ast.Module(body=[copy.deepcopy(loop)],type_ignores=[]),str(H/'session.py'),'exec')
loop_tests=[]
for mode in ('pass','reward_zero','task_timeout','executor_failure','unexpected_thinking','cancelled'):
    started=[];receipt=dict(commands=[],task_results=[])
    def execute(name,argv,timeout):
        started.append(argv)
        assert argv[3]=='run' and argv[2].endswith('/terminal_bench.py')
        assert 'mini_harbor_entry.py'not in ' '.join(argv)
        assert argv[argv.index('--attempts')+1]=='1'
        return 1 if mode=='task_timeout'and len(started)==3 else 0
    def result(job,task):return dict(task=task,passed=not(mode in ('reward_zero','task_timeout')and len(started)==3))
    def audit(*_):return dict(canonical_phase_deltas={'decode':{'failed_calls':int(mode=='executor_failure'and len(started)==3)}},reasoning_tokens=int(mode=='unexpected_thinking'and len(started)==3))
    def safety():
        if mode=='cancelled'and len(started)==2:raise RuntimeError('Synthetic cancellation')
    scope=dict(plan=draft,HERE=H,ROOT=H,SOURCE=H/'q2/benchmark',
        python=draft['harbor_python'],entry=str(H/'q2/benchmark/terminal_bench.py'),
        common_args=['--endpoint',draft['endpoint'],'--model',draft['model_id'],'--suite','core19','--tier','full'],
        receipt=receipt,poll_safety=safety,snapshot=lambda *_:{},execute=execute,
        trial_result=result,audit=audit,save=lambda:None,verify=lambda:None)
    error=None
    try:exec(code,scope)
    except (AssertionError,RuntimeError)as failure:error=type(failure).__name__
    expected=2 if mode=='cancelled'else 3 if mode in ('executor_failure','unexpected_thinking')else 19
    assert len(started)==expected,(mode,len(started))
    assert (error is None)==(expected==19),(mode,error)
    loop_tests.append(dict(mode=mode,attempted=expected,original_task_failure_retained=mode in ('reward_zero','task_timeout')))

review=load('mini_mtp_review',H/'review.py')
sys.path.insert(0,str(H))
review_refusals=[]
with tempfile.TemporaryDirectory(prefix='mini-mtp-review-')as temp:
    root=Path(temp);q2=root/'q2';q2.mkdir()
    binary=root/'synapse-lie-server';binary.write_bytes(b'CPU synthetic executable witness, not a GPU binary\n')
    p=copy.deepcopy(draft);p['server_sha256']=hashlib.sha256(binary.read_bytes()).hexdigest();p['benchmark_source_manifest']['files']={}
    session=dict(server_argv=[str(binary),*p['server_arguments']],commands=[],actual_exit_code=0)
    for index,job in enumerate(p['evaluation']['jobs']):
        directory=q2/'benchmark/jobs'/job['job_name']/(job['task']+'__fixture');directory.mkdir(parents=True)
        raw=dict(task_name='terminal-bench/'+job['task'],started_at='2026-11-06T00:00:00+00:00',
            finished_at='2026-11-06T00:01:00+00:00',verifier_result={'rewards':{'reward':0 if index==2 else 1}},exception_info=None)
        trial=directory/'result.json';trial.write_text(json.dumps(raw))
        audit=dict(task_receipt_sha256=hashlib.sha256(trial.read_bytes()).hexdigest(),reasoning_tokens=0,task_wall_seconds=60,
            mtp=dict(mtp_drafted_tokens=100,mtp_accepted_tokens=80),
            canonical_phase_deltas={x:dict(tokens_per_second=1,failed_calls=0)for x in ('prefill','decode')})
        (q2/'task-metrics').mkdir(exist_ok=True);(q2/'task-metrics'/(job['task']+'-audit.json')).write_text(json.dumps(audit))
        args=[p['harbor_python'],'-B',str(q2/'benchmark/terminal_bench.py'),'run','--attempts','1','--concurrency','1',
            '--agent-timeout','10800','--suite','core19','--tier','full','--task',job['task'],'--job-name',job['job_name']]
        session['commands'].append(dict(name='runner-'+str(index+1).zfill(2),argv=args,actual_exit_code=0,wall_seconds=61))
    proof=dict(passed=True,actual_MTP_drafts=True,thinking_disabled=True)
    def run(plan,serv,admission):
        raw=(json.dumps(plan,sort_keys=True)+'\n').encode();(root/'plan.json').write_bytes(raw)
        (q2/'session.json').write_text(json.dumps(serv));(q2/'admission-proof.json').write_text(json.dumps(admission))
        return review.check(root,hashlib.sha256(raw).hexdigest())
    good=run(p,session,proof)
    assert good['passed']and good['complete']and good['reward_one']==18 and not good['all_tasks_passed']
    for name in ('missing_mtp','thinking_on','cache_fixed','no_actual_drafts','thinking_probe',
                 'wrong_task','extra_attempt','fake_entry','wrong_binary','incomplete_commands'):
        plan,serv,admission=copy.deepcopy(p),copy.deepcopy(session),copy.deepcopy(proof)
        if name=='missing_mtp':
            plan['server_arguments'].remove('--mtp');serv['server_argv'].remove('--mtp')
        if name=='thinking_on':
            plan['server_arguments'][plan['server_arguments'].index('--thinking')+1]='on'
            serv['server_argv'][serv['server_argv'].index('--thinking')+1]='on'
        if name=='cache_fixed':
            plan['server_arguments'][plan['server_arguments'].index('--kv-cache-ram-mb')+1]='4096'
            serv['server_argv'][serv['server_argv'].index('--kv-cache-ram-mb')+1]='4096'
        if name=='no_actual_drafts':admission['actual_MTP_drafts']=False
        if name=='thinking_probe':admission['thinking_disabled']=False
        if name=='wrong_task':serv['commands'][0]['argv'][-3]='foreign'
        if name=='extra_attempt':serv['commands'][0]['argv'][5]='2'
        if name=='fake_entry':serv['commands'][0]['argv'][2]=str(q2/'benchmark/custom_harbor.py')
        if name=='wrong_binary':plan['server_sha256']='0'*64
        if name=='incomplete_commands':serv['commands'].pop()
        try:run(plan,serv,admission)
        except (AssertionError,StopIteration,KeyError,RuntimeError):review_refusals.append(name)
        else:raise AssertionError('Accepted malformed completed evidence: '+name)
    assert run(p,session,proof)['passed']

freeze=load('mini_mtp_freeze',H/'freeze.py')
readiness_refusals=[]
with tempfile.TemporaryDirectory(prefix='mini-mtp-predecessor-')as temp:
    base=Path(temp);freeze.PRIOR=base
    payload=b'{"fixture":"CPU-only predecessor"}\n'
    want=hashlib.sha256(payload).hexdigest()
    (base/'window-plan.json').write_bytes(payload);(base/'window-plan.sha256').write_text(want+'\n')
    finish=dict(passed=True,plan_sha256=want,new_admission=False,artifact_promotion=False)
    verified=dict(passed=True,external_passed=True)
    for name in ('missing_finish','failed_finish','wrong_hash','new_admission','promotion','failed_verification','no_external','no_publication'):
        f,v,p=copy.deepcopy(finish),copy.deepcopy(verified),dict(passed=True)
        if name=='failed_finish':f['passed']=False
        if name=='wrong_hash':f['plan_sha256']='0'*64
        if name=='new_admission':f['new_admission']=True
        if name=='promotion':f['artifact_promotion']=True
        if name=='failed_verification':v['passed']=False
        if name=='no_external':v['external_passed']=False
        if name=='no_publication':p['passed']=False
        for file,value in [('finish-closed-result.json',f),('verification.json',v),('publication-verification.json',p)]:
            (base/file).write_text(json.dumps(value))
        if name=='missing_finish':(base/'finish-closed-result.json').unlink()
        try:freeze.readiness()
        except (AssertionError,FileNotFoundError):readiness_refusals.append(name)
        else:raise AssertionError('Accepted incomplete predecessor: '+name)
    (base/'finish-closed-result.json').write_text(json.dumps(finish))
    (base/'verification.json').write_text(json.dumps(verified))
    (base/'publication-verification.json').write_text(json.dumps(dict(passed=True)))
    assert freeze.readiness()==(verified,want)

for path in H.glob('*.py'):compile(path.read_bytes(),str(path),'exec')
out=dict(passed=True,GPU_used=False,original_Mini_CLI=True,scope_refusals=refused,
    task_loop_controls=loop_tests,review_refusals=review_refusals,
    predecessor_refusals=readiness_refusals,
    original_reward_zero_preserved=True,actual_MTP_required_before_tasks=True,
    source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in H.glob('*.py')})
(H/'host-controls.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items()if k!='source_sha256'},indent=2))
