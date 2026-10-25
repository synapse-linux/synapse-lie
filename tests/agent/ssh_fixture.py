# SPDX-License-Identifier: MIT
"""Owned loopback peer/command for actual SSH terminal-close qualification."""
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

phase, directory, binary, tmux = sys.argv[1:5]
root = Path(directory)
state, project = root/'state', root/'project'
tag = hashlib.sha256(str(state.resolve()).encode()).hexdigest()[:16]
socket = f'/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock'
environment = dict(os.environ,LIE_AGENT_TMUX=tmux,TERM='xterm-256color',LC_ALL='C',
                   ASAN_OPTIONS='detect_leaks=1:halt_on_error=1:symbolize=0',
                   UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1',
                   HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
for key in ('TMUX','TMUX_PANE'):
    environment.pop(key,None)


def run(command, expected=0):
    result = subprocess.run(list(map(str,command)),env=environment,cwd=project,
                            capture_output=True,text=True,timeout=12)
    assert result.returncode == expected,(command,result.returncode,result.stdout,result.stderr)
    assert 'AddressSanitizer' not in result.stderr and 'runtime error:' not in result.stderr,result.stderr
    return result.stdout


def agent(*arguments):
    return run([binary,*arguments,'--workspace',project,'--state-dir',state])


def eventually(function, seconds=15):
    until=time.monotonic()+seconds
    while time.monotonic()<until:
        value=function()
        if value:
            return value
        time.sleep(.05)
    raise AssertionError('Owned remote SSH condition did not complete')


def live_ssh_sessions():
    result=subprocess.run(['loginctl','show-user',str(os.getuid()),'-p','Sessions','--value'],
                          capture_output=True,text=True,timeout=3,check=True)
    rows=[]
    for identifier in result.stdout.split():
        value=subprocess.run(['loginctl','show-session',identifier,'-p','Service','-p','State',
                              '-p','Remote','-p','Leader'],capture_output=True,text=True,timeout=3)
        if value.returncode:
            continue
        row=dict(line.split('=',1) for line in value.stdout.splitlines() if '=' in line)
        row['id']=identifier
        row['leader_exists']=Path('/proc/'+row.get('Leader','0')).exists()
        rows.append(row)
    live=[r for r in rows if r.get('Service')=='sshd' and r.get('Remote')=='yes' and
          r.get('State')!='closing' and r['leader_exists']]
    return {'sessions':rows,'live_ssh_leaders':len(live)}


if phase == 'peer':
    requests=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*unused):
            pass
        def do_POST(self):
            data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append({'monotonic_ns':time.monotonic_ns(),'body':data})
            (root/'requests.json').write_text(json.dumps(requests))
            if len(requests)==1:
                delta={'tool_calls':[{'index':0,'id':'ssh_once','type':'function','function':{
                    'name':'run_command','arguments':json.dumps({'argv':[sys.executable,__file__,
                    'command',str(root),binary,tmux],'timeout_ms':45000})}}]}
                finish='tool_calls'
            else:
                delta,finish={'content':'The controlled command completed after SSH closure.'},'stop'
            frames=[{'choices':[{'index':0,'delta':delta,'finish_reason':None}]},
                    {'choices':[{'index':0,'delta':{},'finish_reason':finish}]}]
            raw=b''.join(b'data: '+json.dumps(v).encode()+b'\n\n' for v in frames)+b'data: [DONE]\n\n'
            self.send_response(200)
            self.send_header('Content-Type','text/event-stream')
            self.send_header('Content-Length',str(len(raw)))
            self.end_headers();self.wfile.write(raw)
    server=HTTPServer(('127.0.0.1',0),Handler)
    server.timeout=.2
    (root/'peer.json').write_text(json.dumps({'port':server.server_port,'pid':os.getpid()}))
    deadline=time.monotonic()+150
    while time.monotonic()<deadline and not (root/'stop-peer').exists():
        server.handle_request()
    server.server_close()
elif phase == 'bootstrap':
    root.mkdir(mode=0o700)
    project.mkdir()
    peer_socket=root/'peer.sock'
    run([tmux,'-S',peer_socket,'-f','/dev/null','new-session','-d','-s','owned-peer',
         sys.executable,__file__,'peer',root,binary,tmux])
    peer=eventually(lambda:json.loads((root/'peer.json').read_text()) if (root/'peer.json').exists() else None)
    created=json.loads(agent('new','--detach','--jsonl','--name','actual-ssh-qualification',
        '--endpoint',f"http://127.0.0.1:{peer['port']}/v1/chat/completions",'--model','fixture',
        '--context','32768','--max-tokens','128','--allow-command','--prompt','Hold the owned command through SSH closure'))
    (root/'session.json').write_text(json.dumps(created))
    eventually(lambda:(root/'command-started').exists())
    identifier=created['id']
    view=next(json.loads(line) for line in agent('sessions','--jsonl').splitlines()
              if json.loads(line)['id']==identifier)
    print(json.dumps({'session':identifier,'status':view,'peer':peer,'socket':socket}))
elif phase == 'command':
    (root/'command-started').touch()
    identifier,=[p.name for p in (state/'sessions').iterdir()]
    def clients():
        return run([tmux,'-S',socket,'list-clients','-t','lie_'+identifier,'-F','#{client_name}']).splitlines()
    eventually(lambda:clients(),seconds=25)
    attached=time.monotonic_ns()
    (root/'attached-observed').touch()
    eventually(lambda:not clients(),seconds=25)
    detached=time.monotonic_ns()
    login=live_ssh_sessions()
    until=time.monotonic()+4
    while login['live_ssh_leaders'] and time.monotonic()<until:
        time.sleep(.1)
        login=live_ssh_sessions()
    time.sleep(1)
    with (root/'counter.txt').open('a') as output:
        output.write('once\n');output.flush();os.fsync(output.fileno())
    record={'attached_monotonic_ns':attached,'detached_monotonic_ns':detached,
            'effect_monotonic_ns':time.monotonic_ns(),'login_after_detach':login}
    (root/'command-completed.json').write_text(json.dumps(record))
    print('Owned command completed once after actual SSH client closure.')
elif phase == 'inspect':
    reconnected=time.monotonic_ns()
    identifier=json.loads((root/'session.json').read_text())['id']
    view=next(json.loads(line) for line in agent('sessions','--jsonl').splitlines()
              if json.loads(line)['id']==identifier)
    output={'session':identifier,'status':view,'inspect_monotonic_ns':reconnected,
            'attached_observed':(root/'attached-observed').exists()}
    if (root/'command-completed.json').exists():
        output['command']=json.loads((root/'command-completed.json').read_text())
        output['counter']=(root/'counter.txt').read_text()
    output['requests']=json.loads((root/'requests.json').read_text())
    with closing(sqlite3.connect(state/'sessions'/identifier/'journal.sqlite')) as db:
        output['effects']=db.execute('SELECT state FROM effects').fetchall()
    print(json.dumps(output))
elif phase == 'cleanup':
    if not (root/'session.json').exists() and (state/'sessions').is_dir():
        identifiers=[p.name for p in (state/'sessions').iterdir()]
        if len(identifiers)==1:
            (root/'session.json').write_text(json.dumps({'id':identifiers[0]}))
    if (root/'session.json').exists():
        identifier=json.loads((root/'session.json').read_text())['id']
        agent('stop',identifier)
    (root/'stop-peer').touch()
    for path in (socket,str(root/'peer.sock')):
        if Path(path).exists():
            result=subprocess.run([tmux,'-S',path,'kill-server'],env=environment,capture_output=True,text=True,timeout=8)
            assert result.returncode in (0,1),(result.returncode,result.stderr)
    print(json.dumps({'owned_cleanup_complete':True}))
else:
    raise AssertionError('Unknown owned SSH fixture phase')
