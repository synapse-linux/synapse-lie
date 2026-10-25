# SPDX-License-Identifier: MIT
"""Actual owned subprocess faults and bounded duplex protocol; no model/tool IO."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

driver = str(Path(sys.argv[1]).resolve())
child = r'''
import json, os, signal, socket, subprocess, sys, time
mode=sys.argv[1]
s=socket.socket(fileno=3)
f=s.makefile('rb')
def send(value): s.sendall(json.dumps(value).encode()+b'\n')
for line in f:
    request=json.loads(line)
    identity=request['id']
    if request['op']=='shutdown':
        send({'protocol':1,'id':identity,'ok':True,'result':{'closed':True}})
        break
    response={'protocol':1,'id':identity,'ok':True,'result':{'pid':os.getpid(),'cwd':os.getcwd(),'stdin_eof':os.read(0,1)==b''}}
    if mode=='wrong_id': response['id']+=1
    elif mode=='wrong_version': response['protocol']=2
    elif mode=='extra': response['unregistered']=True
    elif mode=='duplicate':
        s.sendall(b'{"protocol":1,"id":1,"id":1,"ok":true,"result":{}}\n'); continue
    elif mode=='bad_utf8': s.sendall(b'{"result":"\xff"}\n'); continue
    elif mode=='too_big': s.sendall(b'x'*262145); continue
    elif mode=='truncated': s.sendall(b'{"protocol":1'); os._exit(0)
    elif mode=='log_flood': os.write(1,b'x'*(1024*1024))
    elif mode in ('descendant', 'escaped_descendant'):
        descendant=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)'],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=mode=='escaped_descendant')
        response['result']['descendant']=descendant.pid
    elif mode=='hang':
        signal.signal(signal.SIGTERM,signal.SIG_IGN)
        print(os.getpid(),flush=True)
        while True: time.sleep(0.02)
    elif mode.startswith('nested'):
        count=65 if mode=='nested_limit' else 2 if mode=='nested_duplicate' else 1
        for offset in range(count):
            nested={'protocol':1,'call':1 if mode=='nested_duplicate' else offset+1,'parent':identity,'tool':{'name':'reentrant','arguments':{'path':'file'}}}
            if mode=='nested_parent': nested['parent']+=1
            if mode=='nested_extra': nested['tool']['extra']=True
            send(nested)
            answer=f.readline()
            if not answer: os._exit(0)
            response['result']['nested']=json.loads(answer)
    if mode=='fragmented':
        for byte in json.dumps(response).encode()+b'\n': s.sendall(bytes([byte]))
    else: send(response)
'''

with tempfile.TemporaryDirectory(prefix='lie-agent-runner-') as directory:
    root = Path(directory)
    script = root / 'child.py'
    script.write_text(child)
    commands = root / 'commands.json'

    def run(mode, command=None, timeout=1500, executable=sys.executable, driver_path=driver):
        commands.write_text(json.dumps([command or {'op': 'hello', 'params': {}}]))
        started = time.monotonic()
        result = subprocess.run([driver_path, executable, str(script), mode, str(commands), str(timeout), str(root)],
                                capture_output=True, text=True, timeout=8)
        assert result.returncode == 0, (mode, result.returncode, result.stdout, result.stderr)
        assert not result.stderr, (mode, result.stderr)
        value = json.loads(result.stdout)
        assert value['closed'], value
        return value, time.monotonic()-started

    for mode in ('normal', 'fragmented', 'nested', 'log_flood', 'descendant', 'escaped_descendant'):
        value, _ = run(mode)
        assert len(value['responses']) == 1 and not value['error'], (mode, value)
        assert value['exit_code'] == 0 and value['cleanup_completed'] and value['close_result'] == 0, value
        assert value['last_phase'] == 2, value
        response = value['responses'][0]
        assert response['cwd'] == str(root) and response['stdin_eof']
        try:
            os.kill(response['pid'], 0)
        except ProcessLookupError:
            pass
        else:
            raise AssertionError('Closed runner child remains live')
        if mode == 'nested':
            assert len(value['calls']) == 1 and response['nested']['result']['name'] == 'reentrant'
        if mode == 'log_flood':
            assert value['log_bytes'] == 65536 and value['logs_truncated']
        if mode in ('descendant', 'escaped_descendant'):
            path = Path('/proc') / str(response['descendant']) / 'stat'
            assert not path.exists(), 'Closed runner descendant has not actually been reaped'
    errors = {'wrong_id':'identity', 'wrong_version':'version', 'extra':'shape', 'duplicate':'invalid JSON',
              'bad_utf8':'invalid JSON', 'too_big':'byte limit', 'truncated':'closed',
              'nested_parent':'nested call', 'nested_extra':'nested call', 'nested_duplicate':'nested call',
              'nested_limit':'nested call'}
    for mode, message in errors.items():
        value, _ = run(mode)
        assert not value['responses'] and message in value['error'], (mode, value)
        assert value['last_phase'] == 1, (mode,value)
    value, _ = run('nested', {'op':'hello', 'params':{}, 'no_dispatch':True})
    assert not value['calls'] and value['responses'][0]['nested']['ok'] is False
    value, elapsed = run('hang', timeout=100)
    assert 'timed out' in value['error'] and elapsed < 3, value
    pid = int(value['logs'].strip())
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        pass
    else:
        raise AssertionError('Timed-out runner was not reaped')
    value, _ = run('hang', {'op':'hello', 'params':{}, 'cancel_after':1})
    assert 'cancelled before dispatch' in value['error'] and not value['responses']
    assert value['last_phase']==0,value
    value, _ = run('hang', {'op':'hello', 'params':{}, 'cancel_after':5})
    assert 'cancelled' in value['error'] and not value['responses']
    value, _ = run('normal', executable='/nonexistent/lie-agent-node-fixture')
    assert not value['spawned'] and 'spawn runner' in value['error']
    isolated = root / 'driver-without-helper'
    shutil.copy2(driver, isolated)
    value, _ = run('normal', driver_path=str(isolated))
    assert not value['spawned'] and 'supervisor is missing' in value['error'], value
    helper = Path(driver).with_name('lie-agent-child')
    marker = root / 'startup-must-not-execute'
    rejected = subprocess.run([str(helper),'1','2147483647','-','--',sys.executable,'-c',
                               'from pathlib import Path; Path('+repr(str(marker))+').touch()'],
                              capture_output=True,text=True,timeout=3)
    assert rejected.returncode == 125 and not marker.exists(), (rejected.returncode,rejected.stderr)
print('Runner protocol: fragmented/invalid frames, nested correlation/limits, bounded logs, cancellation, actual timeout/reap and spawn failure passed.')
