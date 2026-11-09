# SPDX-License-Identifier: MIT
"""Run original Mini commands against the selected LIE server, not a patched agent."""
import datetime
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import common
import executor_outcomes
import q2_process
from trial_result import result as trial_result

ROOT=Path(__file__).resolve().parent
plan=common.read(ROOT/'manifest.json')
HERE=ROOT/'q2'
SOURCE=HERE/'benchmark'
receipt=dict(state='STARTING_NOT_READY',started_at=common.now(),commands=[],
             task_results=[],server=None,scope=plan['scope'])
server=None
cancelled=False


def save():
    common.save(HERE/('container-cleanup.json' if '--cleanup-only' in sys.argv else 'session.json'),receipt)


def cancel(_number,_frame):
    global cancelled
    cancelled=True


def verify():
    for name,digest in plan['benchmark_source_manifest']['files'].items():
        path=SOURCE/name
        assert path.resolve()==path and not path.is_symlink() and common.sha(path)==digest,('Mini changed',name)
    harbor=Path(plan['harbor_original_source_root'])
    for name,digest in plan['harbor_original_sources'].items():
        assert common.sha(harbor/name)==digest,('Harbor changed',name)
    assert common.sha(plan['harbor_executable'])==plan['harbor_executable_sha256']


def request(url,payload=None,timeout=10):
    raw=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(url,data=raw,headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as response:
        data=response.read(8*1024**2+1)
        assert len(data)<=8*1024**2,'HTTP observation exceeds bound'
    return json.loads(data)


def snapshot(name):
    value=request(plan['management_endpoint']+'/actuator/llm')
    common.save(HERE/(name+'.json'),value,True)
    return value


def poll_safety():
    assert not cancelled,'Session interrupted'
    assert server is None or server.poll() is None,('Server exited',server.returncode if server else None)


def execute(name,argv,timeout):
    row=dict(name=name,argv=argv,started_at=common.now())
    receipt['commands'].append(row);receipt['state']=name.upper();save()
    env=dict(os.environ,LC_ALL='C',PYTHONDONTWRITEBYTECODE='1',PYTHONNOUSERSITE='1',
             HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1',
             UV_CACHE_DIR=plan['uv_cache_dir'],UV_PYTHON_INSTALL_DIR=plan['uv_python_dir'],
             LITELLM_LOCAL_MODEL_COST_MAP='True',DO_NOT_TRACK='true',OPENAI_API_KEY='local')
    env['PATH']=str(Path(plan['harbor_executable']).parent)+os.pathsep+env.get('PATH','')
    env.pop('PYTHONPATH',None)
    start=time.monotonic()
    with (HERE/(name+'.log')).open('xb') as log:
        child=subprocess.Popen(argv,cwd=SOURCE,env=env,stdout=log,stderr=subprocess.STDOUT)
        row['identity']=q2_process.identity(child.pid);save()
        try:
            while child.poll() is None:
                poll_safety()
                assert time.monotonic()-start<timeout,('Command deadline',name)
                time.sleep(.5)
        finally:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:child.wait(timeout=10)
                    except subprocess.TimeoutExpired:child.kill();child.wait(timeout=10)
            row.update(actual_exit_code=child.wait(),ended_at=common.now(),wall_seconds=time.monotonic()-start)
            save()
    return row['actual_exit_code']


def audit(task,job,before,after):
    phases={}
    for phase in ('prefill','decode'):
        a,b=before['throughput'][phase],after['throughput'][phase]
        delta={k:b[k]-a[k]for k in ('calls','tokens','duration_ns','failed_calls')}
        assert all(type(v)is int and v>=0 for v in delta.values()),'Invalid phase counters'
        delta['tokens_per_second']=delta['tokens']*1e9/delta['duration_ns'] if delta['duration_ns'] else None
        phases[phase]=delta
    raw=common.read(next(job.glob('*__*/result.json')))
    started=datetime.datetime.fromisoformat(raw['started_at'])
    ended=datetime.datetime.fromisoformat(raw['finished_at'])
    assert ended>=started
    a,b=before['scheduler'],after['scheduler']
    mtp={k:b['executor'][k]-a['executor'][k]for k in ('mtp_drafted_tokens','mtp_accepted_tokens')}
    assert all(v>=0 for v in mtp.values())
    value=dict(task=task,canonical_phase_deltas=phases,mtp=mtp,
        task_wall_seconds=(ended-started).total_seconds(),
        generated_tokens=b['generated_tokens']-a['generated_tokens'],
        reasoning_tokens=b['reasoning_tokens']-a['reasoning_tokens'],
        completions_before=before.get('completions'),completions_after=after.get('completions'),
        loops_before=before.get('token_loops'),loops_after=after.get('token_loops'),
        task_receipt_sha256=common.sha(next(job.glob('*__*/result.json'))),
        scope='Original Harbor task wall time and separately measured shared-core phase counters; MTP drafts are not output tokens.')
    common.save(HERE/'task-metrics'/(task+'-audit.json'),value,True)
    return value


def cleanup():
    verify()
    sys.path.insert(0,str(SOURCE))
    spec=importlib.util.spec_from_file_location('original_mini_cleanup',SOURCE/'terminal_bench.py')
    mini=importlib.util.module_from_spec(spec);spec.loader.exec_module(mini)
    configs=[];projects=set()
    for job in plan['evaluation']['jobs']:
        config=SOURCE/'.runner/configs'/(job['job_name']+'.json')
        if config.is_file():
            value=common.read(config);assert value['job_name']==job['job_name']
            configs.append(value)
        directory=SOURCE/'jobs'/job['job_name']
        if directory.is_dir():
            projects.update(p.name.casefold()+'__env'for p in directory.iterdir()if p.is_dir()and '__'in p.name)
    mini.cleanup_interrupted_containers(configs,runtime='docker')
    query=subprocess.run(['docker','ps','-a','--format','{{.ID}}\t{{.Label "com.docker.compose.project"}}'],capture_output=True,text=True,timeout=30)
    remaining=[line for line in query.stdout.splitlines()if '\t'in line and line.split('\t',1)[1].casefold()in projects]
    receipt['container_closure']=dict(owned_projects=sorted(projects),owned_containers_remaining=remaining,query_actual_exit_code=query.returncode)
    save()
    assert query.returncode==0 and not remaining,'Owned container cleanup incomplete'


for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,cancel)
if '--cleanup-only'in sys.argv:
    cleanup();raise SystemExit(0)

try:
    verify()
    for port in (8000,19880):
        with socket.socket()as sock:sock.bind(('127.0.0.1',port))
    argv=[str(ROOT/'synapse-lie-server'),*plan['server_arguments']]
    receipt['server_argv']=argv
    with (HERE/'server.log').open('xb')as log:
        server=subprocess.Popen(argv,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    receipt['server']=q2_process.identity(server.pid);save()
    deadline=time.monotonic()+600
    while time.monotonic()<deadline:
        poll_safety()
        try:
            metadata=request(plan['endpoint']+'/models')
            if metadata.get('data'):break
        except (OSError,ValueError):pass
        time.sleep(1)
    else:raise RuntimeError('Original model readiness timeout')
    assert len(metadata['data'])==1 and metadata['data'][0]['id']==plan['model_id']
    assert metadata['data'][0]['context_length']==262144
    receipt['models']=metadata;receipt['ready_at']=common.now();save()
    before=snapshot('admission-before')
    assert before['backend']['mtp']is True and before['backend']['max_decode_output_tokens']>1,'MTP unavailable'
    response=request(plan['endpoint']+'/chat/completions',plan['admission_request'],timeout=600)
    common.save(HERE/'admission-response.json',response,True)
    after=snapshot('admission-after')
    choice=response['choices'][0]
    assert response['usage']['prompt_tokens']>=2048,'Admission prefix below intended cache geometry'
    assert choice['message'].get('content','').strip(),'Empty admission response'
    assert choice['message'].get('reasoning_content','').strip(),'No actual thinking response'
    assert after['scheduler']['reasoning_tokens']>before['scheduler']['reasoning_tokens'],'No actual reasoning tokens'
    assert after['scheduler']['executor']['mtp_drafted_tokens']>before['scheduler']['executor']['mtp_drafted_tokens'],'No actual MTP draft'
    # Unscored application guard before original Mini: retain real assistant
    # history and extend its prefix, exercising live-cache MTP continuation.
    history=[*plan['admission_request']['messages'],dict(role='assistant',content=choice['message']['content'])]
    reuse_before=after
    assert plan['admission_cache_reuse_steps']==3
    for index in range(plan['admission_cache_reuse_steps']):
        poll_safety()
        message=dict(role='user',content=f'Continue with the integers from {41+40*index} to {80+40*index}, separated by spaces. Do not add an explanation.')
        payload=dict(plan['admission_request'],messages=[*history,message])
        common.save(HERE/f'prefix-probe-{index+1}-request.json',payload,True)
        reply=request(plan['endpoint']+'/chat/completions',payload,timeout=600)
        common.save(HERE/f'prefix-probe-{index+1}-response.json',reply,True)
        after=snapshot(f'prefix-probe-{index+1}-after')
        content=reply['choices'][0]['message']
        assert content.get('content','').strip()and content.get('reasoning_content','').strip()
        assert after['ready']and after['backend']['mtp']is True
        assert after['scheduler']['reasoning_tokens']>reuse_before['scheduler']['reasoning_tokens']
        assert after['scheduler']['failed']==before['scheduler']['failed']
        history.extend([message,dict(role='assistant',content=content['content'])])
    actual_reused=after['throughput']['cached_tokens']-reuse_before['throughput']['cached_tokens']
    assert actual_reused>0,'No actual prefix-cache reuse in application admission'
    common.save(HERE/'admission-proof.json',dict(passed=True,MTP_capability=True,actual_MTP_drafts=True,
        thinking_enabled=True,actual_reasoning_tokens=True,quality_gate=False,unscored_prefix_requests=3,actual_cached_tokens=actual_reused,
        exact_internal_KV_only_branch_capture_claimed=False),True)
    common_args=['--endpoint',plan['endpoint'],'--model',plan['model_id'],'--suite','core19','--tier','full']
    python=plan['harbor_python'];entry=str(SOURCE/'terminal_bench.py')
    assert execute('doctor',[python,'-B',entry,'doctor',*common_args],180)==0,'Original Mini doctor failed'
    (HERE/'task-metrics').mkdir()
    for index,job in enumerate(plan['evaluation']['jobs']):
        poll_safety();before=snapshot(job['task']+'-before')
        command=[python,'-B',entry,'run',*common_args,'--task',job['task'],
            '--attempts','1','--concurrency','1','--agent-timeout','10800',
            '--platform','strix-halo','--model-name','Qwen3.8-Flash-Next',
            '--engine','synapse-lie','--engine-version',plan['server_sha256'][:16],
            '--backend','rocm','--quant','Q2','--inference-profile',plan['inference_profile'],
            '--tag',plan['label'],'--job-name',job['job_name']]
        code=execute('runner-'+str(index+1).zfill(2),command,12600)
        after=snapshot(job['task']+'-after')
        directory=SOURCE/'jobs'/job['job_name']
        value=trial_result(directory,job['task'])
        value['runner_exit']=code
        value['diagnostics']=audit(job['task'],directory,before,after)
        receipt['task_results'].append(value);save();verify()
        value['executor_outcome']=executor_outcomes.classify(before,after,value)
        save()
        assert value['diagnostics']['reasoning_tokens']>=0,'Invalid reasoning counter'
        if value['diagnostics']['generated_tokens']:
            assert value['diagnostics']['reasoning_tokens']>0,'Thinking not observed in an exercised task'
        # Reward 0 and task exceptions remain original results, with no retry.
        # A nonterminal/missing receipt already refuses above; do not fabricate it.
    receipt.update(state='COMPLETE_ORIGINAL_TASK_RESULTS_REVIEW_PENDING',actual_exit_code=0)
except BaseException as error:
    receipt.update(state='FAILED_RETAINED',actual_exit_code=1,error=repr(error))
finally:
    if server is not None:
        if server.poll()is None:
            server.terminate()
            try:server.wait(timeout=45)
            except subprocess.TimeoutExpired:server.kill();server.wait(timeout=10)
        receipt['server_actual_exit_code']=server.returncode
    try:cleanup()
    except BaseException as error:receipt.update(state='CLOSURE_FAILED_RETAINED',actual_exit_code=1,closure_error=repr(error))
    receipt['ended_at']=common.now();save()
raise SystemExit(receipt['actual_exit_code'])
