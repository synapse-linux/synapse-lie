# SPDX-License-Identifier: MIT
"""Kill the actual C owner; a stopped owned supervisor must retain its lease.

Private HTTP/script fixtures only. Subreaping applies to this test process;
pidfds identify its exact descendants for failure cleanup, never foreign jobs.
"""
import ctypes
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

binary, sources = [Path(p).resolve() for p in sys.argv[1:3]]
node = Path(sys.argv[3]).resolve() if len(sys.argv) == 4 else None
libc = ctypes.CDLL(None, use_errno=True)
assert libc.prctl(36, 1, 0, 0, 0) == 0  # PR_SET_CHILD_SUBREAPER, test-owned only.
libc.pidfd_open.argtypes = [ctypes.c_int, ctypes.c_uint]
libc.pidfd_send_signal.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]


def pidfd_open(pid):
    fd = libc.pidfd_open(pid, 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), 'Cannot open owned fixture pidfd')
    return fd


def pidfd_signal(fd, number):
    if libc.pidfd_send_signal(fd, number, None, 0):
        error = ctypes.get_errno()
        if error == 3:
            raise ProcessLookupError(error, 'Owned fixture process exited')
        raise OSError(error, 'Cannot signal owned fixture pidfd')


requests, failures = [], []
mode, project, worker = None, None, None
env = dict(os.environ, GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1')
for key in ('TMUX', 'TMUX_PANE', 'LIE_AGENT_BACKEND', 'LIE_AGENT_MODEL_PATH'):
    env.pop(key, None)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(body)
            name, arguments = 'run_command', {'argv': [sys.executable, str(worker), str(project)], 'timeout_ms': 60000}
            if mode == 'plugin':
                name = next(t['function']['name'] for t in body['tools'] if t['function']['name'].endswith('_busy'))
                arguments = {}
            call = {'index': 0, 'id': 'owned_lifetime', 'type': 'function',
                    'function': {'name': name, 'arguments': json.dumps(arguments)}}
            frames = [{'choices': [{'index': 0, 'delta': {'tool_calls': [call]}, 'finish_reason': None}]},
                      {'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]}]
            data = (''.join('data: '+json.dumps(f)+'\n\n' for f in frames)+'data: [DONE]\n\n').encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as error:
            failures.append(repr(error))
            self.close_connection = True


def eventually(function, timeout=8):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        result = function()
        if result:
            return result
        time.sleep(0.01)
    raise AssertionError('Owned lifetime fixture did not retire')


def read_ready(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix='lie-agent-owned-lifetime-') as directory:
        root = Path(directory)
        escaped = root / 'escaped.py'
        escaped.write_text('''import os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
root = Path(sys.argv[1])
(root / 'escaped-ready').write_text(str(os.getpid()))
time.sleep(60)
(root / 'late-effect').write_text('Escaped child outlived its owner')
''')
        worker = root / 'worker.py'
        worker.write_text('''import json, os, signal, subprocess, sys, time
from pathlib import Path
root = Path(sys.argv[1])
signal.signal(signal.SIGTERM, signal.SIG_IGN)
os.setpgid(0, os.getpgid(os.getppid()))  # Leave the primary's original group.
child = subprocess.Popen([sys.executable, %s, str(root)], start_new_session=True)
while not (root / 'escaped-ready').exists(): time.sleep(0.001)
with (root / 'invocations').open('a') as output: output.write('once\\n')
(root / 'ready.json').write_text(json.dumps({'primary': os.getpid(), 'supervisor': os.getppid(), 'escaped': child.pid}))
deadline = time.monotonic()+60
while time.monotonic() < deadline: pass
(root / 'late-effect').write_text('Primary outlived its owner')
''' % repr(str(escaped)))
        package = root / 'plugin'
        package.mkdir()
        entry = package / 'plugin.mjs'
        entry.write_text('''import {writeFileSync, appendFileSync, existsSync} from 'node:fs';
import {spawn} from 'node:child_process';
export default {api:1, tools:[{name:'busy', description:'Owned CPU lifetime fixture', effect:'command',
parameters:{type:'object',properties:{},additionalProperties:false}, execute(_, context) {
  const root=context.workspace;
  process.on('SIGTERM',()=>{});
  const child=spawn(%s,[%s,root],{detached:true,stdio:'ignore'});
  while (!existsSync(root+'/escaped-ready')) {}
  appendFileSync(root+'/invocations','once\\n');
  writeFileSync(root+'/ready.json',JSON.stringify({primary:process.pid,supervisor:process.ppid,escaped:child.pid}));
  const deadline=Date.now()+60000;
  while(Date.now()<deadline) {}
  writeFileSync(root+'/late-effect','Busy JavaScript outlived its owner');
  return {};
}}]};
''' % (json.dumps(sys.executable), json.dumps(str(escaped))))
        manifest = package / 'manifest.json'
        manifest.write_text(json.dumps({'schema':1,'id':'owned-lifetime','version':'0.1.0','api':1,
                                        'entry':'./plugin.mjs','dependencies':{}}))
        profile = root / 'profile.json'
        profile.write_text(json.dumps({'schema':1,'node':str(node),'runner':str(sources / 'runner.mjs'),
                                       'plugins':[str(manifest)],'timeout_ms':60000}))
        for mode in (['command', 'plugin'] if node else ['command']):
            project = root / ('workspace-'+mode)
            project.mkdir()
            state = root / ('state-'+mode)
            common = [str(binary),'run','--workspace',str(project),'--state-dir',str(state),
                      '--endpoint',f'http://127.0.0.1:{server.server_port}/v1/chat/completions',
                      '--model','owned-fixture','--allow-command','--jsonl']
            if mode == 'plugin':
                common += ['--plugins',str(profile)]
            owner = subprocess.Popen([*common,'--prompt','Run the owned lifetime fixture'], env=env,
                                     cwd=project,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            owned = {}
            supervisor = None
            try:
                ready = eventually(lambda: read_ready(project / 'ready.json'))
                for label, pid in ready.items():
                    owned[label] = pidfd_open(pid)
                supervisor = ready['supervisor']
                assert Path(f'/proc/{supervisor}/exe').resolve().name == 'lie-agent-child', ready
                assert Path(f'/proc/{supervisor}/stat').read_text().rsplit(')',1)[1].split()[1] == str(owner.pid)
                session_dir, = (state / 'sessions').iterdir()
                session = session_dir.name
                guard = session_dir / 'owner.lock'
                for pid in (ready['primary'], supervisor):
                    assert os.stat(f'/proc/{pid}/fd/4').st_ino == guard.stat().st_ino
                    assert os.stat(f'/proc/{pid}/fd/4').st_dev == guard.stat().st_dev
                with sqlite3.connect(session_dir / 'journal.sqlite') as db:
                    assert db.execute('SELECT state FROM effects').fetchall() == [('dispatched',)]
                # Freeze the supervisor to make lease retention after owner death
                # observable, rather than depending on a sub-millisecond race.
                pidfd_signal(owned['supervisor'], signal.SIGSTOP)
                eventually(lambda: Path(f'/proc/{supervisor}/stat').read_text().rsplit(')',1)[1].split()[0] == 'T')
                owner.kill()
                out, err = owner.communicate(timeout=5)
                assert owner.returncode == -signal.SIGKILL, (out, err)
                assert 'AddressSanitizer' not in err and 'runtime error:' not in err, err
                with guard.open('rb') as lock:
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        pass
                    else:
                        raise AssertionError('Writer lease released while owned tree is still live')
                before = len(requests)
                refused = subprocess.run([*common,'--session',session],env=env,capture_output=True,text=True,timeout=8)
                assert refused.returncode == 1 and 'live owner' in refused.stderr, (refused.stdout,refused.stderr)
                assert len(requests) == before
                with sqlite3.connect(session_dir / 'journal.sqlite') as db:
                    assert db.execute('SELECT state FROM effects').fetchall() == [('dispatched',)]
                pidfd_signal(owned['supervisor'], signal.SIGCONT)
                got, status = eventually(lambda: os.waitpid(supervisor,os.WNOHANG)[0:2] if Path(f'/proc/{supervisor}/stat').exists() and
                                         Path(f'/proc/{supervisor}/stat').read_text().rsplit(')',1)[1].split()[0] == 'Z' else None)
                assert got == supervisor and os.waitstatus_to_exitcode(status) == -signal.SIGKILL, status
                for label in ('primary','escaped'):
                    assert not Path(f'/proc/{ready[label]}').exists(), (label,ready)
                with guard.open('rb') as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
                for _ in range(2):
                    recovered = subprocess.run([*common,'--session',session],env=env,capture_output=True,text=True,timeout=8)
                    assert recovered.returncode == 3, (recovered.stdout,recovered.stderr)
                    assert 'AddressSanitizer' not in recovered.stderr and 'runtime error:' not in recovered.stderr
                with sqlite3.connect(session_dir / 'journal.sqlite') as db:
                    assert db.execute('SELECT state FROM effects').fetchall() == [('outcome_unknown',)]
                assert len(requests) == before and (project / 'invocations').read_text() == 'once\n'
                assert not (project / 'late-effect').exists() and not failures, failures
            finally:
                if owner.poll() is None:
                    owner.kill()
                    owner.communicate(timeout=5)
                for fd in owned.values():
                    for number in (signal.SIGCONT,signal.SIGKILL):
                        try:
                            pidfd_signal(fd,number)
                        except ProcessLookupError:
                            pass
                    os.close(fd)
                # Failure cleanup reaps only this test's adopted children.
                deadline = time.monotonic()+5
                while time.monotonic() < deadline:
                    try:
                        pid,_ = os.waitpid(-1,os.WNOHANG)
                    except ChildProcessError:
                        break
                    if not pid:
                        time.sleep(0.01)
        print('Actual C owner SIGKILL: lease retained through frozen supervisor, ignored TERM, escaped descendants retired, unknown outcome recovered without replay.')
finally:
    server.shutdown()
    thread.join()
    server.server_close()
