#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepared, pinned original-model AR window. Default: read-only preparation.

Execution requires the operator's explicit approval to stop/start this exact
reference container. Keep the own lease through child retirement and restoration.
"""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CONTAINER = '5917f7e59b320cd4a75ca30a31cc01f49987f3ccc1f59d811e0f65a10bb6660a'
IMAGE = 'sha256:05620ace4085baa58e1e4049cd6e9512c5c54959d32744019766672a5d2c824a'
CONFIG = 'a4de4624a2ab3346504c48585a7dff773839b7e9804f07f4fad990922448c2a7'
EXE = ROOT / 'capsules/31482bf8fc6e1531/build/dgx-spark-cuda-release/synapse-lie-bench'
EXE_SHA = 'd838a723d2be72c4031deb7d7dca8d52f3dd29f73384b571e7599501aa2a3e03'
BASE = ROOT / 'capsules/92af78173a7660c1/build/dgx-spark-cuda-release/synapse-lie-bench'
BASE_SHA = 'c473ed777e018bd24780bc1ea60a4d3f818bd6f58e0e69de5bd122d25d54c7a1'
TOKENS = ROOT / 'evidence/original-ar-r3/reference-data/prompt.tokens'
TOKEN_SHA = 'f90af67de2997980d7b2aff8e319f511da9c3d6d9a16079e89868287d3badc9b'
MODEL = '/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534'


def inspect_reference():
    r = subprocess.run(['docker', 'inspect', CONTAINER], capture_output=True, text=True, timeout=15)
    r.check_returncode()
    x = json.loads(r.stdout)[0]
    digest = hashlib.sha256(json.dumps(x['Config'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if x['Id'] != CONTAINER or x['Image'] != IMAGE or digest != CONFIG:
        raise RuntimeError('Reference container identity/configuration changed')
    return x


def health():
    with urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5) as f:
        x = json.load(f)
    if not x.get('ok') or x.get('busy') or x.get('requests_running') != 0:
        raise RuntimeError('Reference is not healthy and idle')
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runner', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--execute-authorized-window', action='store_true')
    args = p.parse_args()
    args.runner = args.runner.resolve()
    out = args.output.resolve()
    if not out.is_relative_to(ROOT / 'evidence') or not args.runner.is_relative_to(ROOT / 'capsules'):
        p.error('Expected owned evidence and immutable runner capsule')
    if os.uname().machine != 'aarch64' or os.environ.get('SSH_CONNECTION', '').split()[2:3] != ['192.168.5.158']:
        p.error('Expected the dedicated .158 SSH/AArch64 host')
    out.mkdir(exist_ok=False)
    spec = importlib.util.spec_from_file_location('spark_run', args.runner)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    lock = ROOT / 'coordination/gpu.lock'
    lease = os.open(lock, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    record = {'execute': args.execute_authorized_window, 'started_ns': time.time_ns(),
              'authorization': 'Owner explicitly authorizes stopping TensorFold on dedicated .158 for experiments, 2026-10-03',
              'executable_sha256': EXE_SHA,
              'supervisor': runner.identity(os.getpid()), 'errors': [], 'restored': False,
              'runner_sha256': hashlib.sha256(args.runner.read_bytes()).hexdigest(), 'arms': []}
    attempted_stop = False
    interrupted = []
    old_signals = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    def interrupt(sig, _frame):
        interrupted.append(sig)
    for s in old_signals:
        signal.signal(s, interrupt)
    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2) + '\n')
    def docker(action):
        argv = ['docker', action] + (['--time', '120'] if action == 'stop' else []) + [CONTAINER]
        r = subprocess.run(argv, capture_output=True, text=True, timeout=150)
        save(action + '.json', {'argv': argv, 'exit_code': r.returncode, 'stdout': r.stdout, 'stderr': r.stderr})
        r.check_returncode()
    before = None
    try:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record['lease'] = runner.check_lease(lease, lock)
        if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
            raise RuntimeError('Unexpected lease identity')
        before = inspect_reference()
        save('reference-before.json', before)
        if not before['State']['Running']:
            raise RuntimeError('Expected running reference before window')
        identity = runner.identity(before['State']['Pid'])
        if not identity:
            raise RuntimeError('Reference process disappeared')
        runner.REFERENCE = {identity['pid']: identity['start_ticks']}
        record['reference_before'] = identity
        thermal = runner.sensors()
        with (out / 'preflight.jsonl').open('x') as log:
            runner.sample(log, thermal)
        save('health-before.json', health())
        if hashlib.sha256(EXE.read_bytes()).hexdigest() != EXE_SHA:
            raise RuntimeError('Qualified executable changed')
        ids = list(map(int, TOKENS.read_text().split()))
        if len(ids) != 34 or hashlib.sha256(b''.join(i.to_bytes(4, 'little') for i in ids)).hexdigest() != TOKEN_SHA:
            raise RuntimeError('Reference physical prompt changed')
        if hashlib.sha256(BASE.read_bytes()).hexdigest()!=BASE_SHA:
            raise RuntimeError('Baseline executable changed')
        for label in ['gpu-tiles','gpu-graph','initcheck']:
            qualified=json.loads((ROOT/'evidence/attention-tiles-r3'/label/'result.json').read_text())
            if qualified['exit_code'] or qualified['child_exit_code']:
                raise RuntimeError('Candidate qualification is not complete: '+label)
        prompts={}
        for size in [8192,131072]:
            # Controlled physical-token workload: number-list filler inside the
            # original user message, followed by its intact question/template.
            filler=[16,11,220,17,11,220,18,11,220,19,11,220]
            padding=size-len(ids)
            prompt=ids[:3]+(filler*((padding+len(filler)-1)//len(filler)))[:padding]+ids[3:]
            assert len(prompt)==size
            path=out/(str(size)+'.tokens');path.write_text(' '.join(map(str,prompt))+'\n')
            prompts[size]={'path':str(path),'ids':prompt,'sha256_i32_le':hashlib.sha256(b''.join(i.to_bytes(4,'little') for i in prompt)).hexdigest()}
        record['prompt_sha256_i32_le']={str(n):v['sha256_i32_le'] for n,v in prompts.items()}
        record['baseline_sha256']=BASE_SHA
        record['scope']='Original model, matched LIE before/after at 8K and 128K; one observation per arm, no repeated performance qualification'
        save('plan.json',record)
        if args.execute_authorized_window:
            for size,v in prompts.items():
                body={'model':'Qwen3.8-Flash-Next','prompt':v['ids'],'max_tokens':32,'temperature':0,'top_k':20,'top_p':.95,'seed':1234,'draft':False,'stream':False,'return_token_ids':True}
                save('reference-request-'+str(size)+'.json',body)
                request=urllib.request.Request('http://127.0.0.1:8000/v1/completions',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
                try:
                    with urllib.request.urlopen(request,timeout=1800) as f:reply=json.load(f)
                    save('reference-response-'+str(size)+'.json',reply)
                    assert reply['usage']['prompt_tokens']==size
                    assert reply.get('tensorfold',{}).get('cached',0)==0
                    print(json.dumps({'reference_prompt':size,'usage':reply.get('usage'),'timings':reply.get('tensorfold')}),flush=True)
                except Exception as exc:
                    save('reference-error-'+str(size)+'.json',{'type':type(exc).__name__,'message':str(exc)})
                save('reference-health-'+str(size)+'.json',health())
            if interrupted:
                raise RuntimeError('Interrupted before reference stop')
            attempted_stop = True  # Restore even if docker stop reports an error.
            docker('stop')
            if inspect_reference()['State']['Running']:
                raise RuntimeError('Reference did not stop')
            if interrupted:
                raise RuntimeError('Interrupted before LIE launch')
            for size,v in prompts.items():
                observed={}
                for label,exe in [('baseline',BASE),('tiled',EXE)]:
                    if interrupted:raise RuntimeError('Interrupted before arm')
                    name=label+'-'+str(size)
                    command=[str(exe),'--model',MODEL,'--tokens',v['path'],'--context','262144','--chunk','2048','--output-tokens','32','--concurrency','1','--temperature','0','--top-k','20','--top-p','.95','--seed','1234','--memory-budget-mib','98304','--timeout','3600','--output',str(out/(name+'.jsonl'))]
                    record['arms'].append({'name':name,'command':command});save('plan.json',record)
                    old_argv=sys.argv
                    try:
                        sys.argv=[str(args.runner),'--root',str(ROOT),'--output',str(out/name),'--exclusive-model','--memory-budget-mib','98304','--timeout','3900','--']+command
                        code=runner.main(lease_fd=lease);record['arms'][-1]['exit_code']=code;record['model_exit_code']=code
                        save('plan.json',record)
                    finally:
                        sys.argv=old_argv
                        for sig in old_signals:signal.signal(sig,interrupt)
                    if code:raise RuntimeError('Model arm failed: '+name)
                    rows=[json.loads(line) for line in (out/(name+'.jsonl')).read_text().splitlines()]
                    observed[label]=next(row for row in rows if row['event']=='request')
                    print(json.dumps({'arm':name,'request':{k:v for k,v in observed[label].items() if k not in ['ids','token_ns']}}),flush=True)
                if observed['baseline']['ids']!=observed['tiled']['ids']:
                    raise RuntimeError('Output IDs differ before/after at '+str(size))
                save('comparison-'+str(size)+'.json',{'output_ids_equal':True,'baseline':observed['baseline'],'tiled':observed['tiled']})

    except Exception as exc:
        record['errors'].append({'phase': 'prepare-or-run', 'type': type(exc).__name__, 'message': str(exc)})
    finally:
        if attempted_stop:
            try:
                runner.check_lease(lease, lock)
                # Never reload ~105 GiB while an inference child remains alive.
                for arm in record['arms']:
                    result_path=out/arm['name']/'result.json'
                    if result_path.exists():
                        terminal=json.loads(result_path.read_text())
                        for item in [terminal.get('child')]+terminal.get('remaining_owned_identities',[]):
                            if item and (now:=runner.identity(item['pid'])) and now['start_ticks']==item['start_ticks'] and now['state']!='Z':
                                raise RuntimeError('Owned process remains; restore deferred')
                    elif (out/arm['name']/'start.json').exists():
                        raise RuntimeError('Missing terminal child receipt; restore deferred')
                current = inspect_reference()
                if not current['State']['Running']:
                    clients = runner.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'])
                    if clients.strip():
                        raise RuntimeError('GPU still occupied; reference restore deferred')
                    docker('start')
                deadline = time.monotonic() + 600
                while True:
                    current = inspect_reference()
                    if not current['State']['Running']:
                        raise RuntimeError('Reference exited during restoration')
                    try:
                        restored_health = health()
                        break
                    except (OSError, ValueError, RuntimeError):
                        if time.monotonic() >= deadline:
                            raise RuntimeError('Reference health restoration timed out')
                        time.sleep(2)
                for field in ('Config', 'HostConfig', 'Mounts', 'Image', 'Id'):
                    if current[field] != before[field]:
                        raise RuntimeError('Restored reference configuration differs: ' + field)
                save('reference-after.json', current)
                save('health-after.json', restored_health)
                record['reference_after'] = runner.identity(current['State']['Pid'])
                record['restored'] = True
            except Exception as exc:
                record['errors'].append({'phase': 'restore', 'type': type(exc).__name__, 'message': str(exc)})
        record['ended_ns'] = time.time_ns()
        record['signals'] = interrupted
        record['exit_code'] = 125 if record['errors'] else record.get('model_exit_code', 0)
        save('result.json', record)
        os.close(lease)
        for s, handler in old_signals.items():
            signal.signal(s, handler)
    print(json.dumps(record), flush=True)
    return record['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
