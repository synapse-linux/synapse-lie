# SPDX-License-Identifier: MIT
"""Measure actual persistent C owners and trusted extensions on owned CPU peers.

No original-weight model, GPU, package installation, host tuning or foreign
process is used. Reports distinguish cold/warm latency, expected journal growth,
idle RSS/fds/threads, process identities and measured cancellation/retirement.
"""
import argparse
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
import platform
from pathlib import Path
import pty
import select
import shutil
import signal
import socket
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import traceback

SOURCE = Path(__file__).resolve().parents[1]
POLICY_PATH = SOURCE/'tests/agent/resource_qualification.json'
POLICY = json.loads(POLICY_PATH.read_text())
PLUGIN = 'p_'+hashlib.sha256(b'resource-fixture').hexdigest()[:12]+'_echo'
MCP = 'm_'+hashlib.sha256(b'one\necho').hexdigest()[:12]+'_echo'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+'.tmp')
    with temporary.open('w') as output:
        json.dump(value, output, indent=2)
        output.write('\n')
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)


def wait(function, timeout=12):
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        result = function()
        if result:
            return result
        time.sleep(.005)
    raise AssertionError('Owned resource qualification condition timed out')


def process(pid):
    root = Path('/proc')/str(pid)
    try:
        values = (root/'stat').read_text().rsplit(')', 1)[1].split()
        status = dict(line.split(':', 1) for line in (root/'status').read_text().splitlines() if ':' in line)
        assert int(status['Uid'].split()[0]) == os.getuid()
        return {'pid': pid, 'start': int(values[19]), 'state': values[0],
                'cpu_seconds': (int(values[11])+int(values[12]))/os.sysconf('SC_CLK_TCK'),
                'rss_bytes': int(status.get('VmRSS', '0 kB').split()[0])*1024,
                'hwm_bytes': int(status.get('VmHWM', '0 kB').split()[0])*1024,
                'threads': int(status['Threads']), 'fds': len(list((root/'fd').iterdir()))}
    except (FileNotFoundError, ProcessLookupError):
        return None


def gone(identity):
    # Retirement needs identity only. During exit (or while nondumpable), a
    # same-UID process can still have a readable stat but deny fd enumeration.
    # Do not hide that error in live resource accounting or mark it as gone.
    try:
        values = (Path('/proc')/str(identity['pid'])/'stat').read_text().rsplit(')', 1)[1].split()
        return int(values[19]) != identity['start']
    except (FileNotFoundError, ProcessLookupError):
        return True


def descendants(pid):
    """Read all thread child lists; only descend from explicitly owned roots."""
    result, pending = {}, [pid]
    while pending:
        current = pending.pop()
        if current in result:
            continue
        item = process(current)
        if item is None:
            continue
        result[current] = item
        for task in (Path('/proc')/str(current)/'task').glob('*'):
            try:
                pending.extend(int(value) for value in (task/'children').read_text().split())
            except FileNotFoundError:
                pass
    return list(result.values())


class Model:
    def __init__(self, name, arguments):
        self.name, self.arguments = name, arguments
        self.requests, self.errors, self.times, self.summary_requests = 0, [], [], 0
        self.hold, self.entered, self.release = False, threading.Event(), threading.Event()
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                start = time.monotonic()
                try:
                    request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                    owner.requests += 1
                    if owner.hold:
                        data = b'data: {"choices":[{"index":0,"delta":{"content":"Held synthetic response"},"finish_reason":null}]}\n\n'
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream')
                        self.end_headers()
                        self.wfile.write(data)
                        self.wfile.flush()
                        owner.entered.set()
                        owner.release.wait(20)
                        self.close_connection = True
                        return
                    if 'tools' not in request:
                        assert any(message.get('role')=='system' and 'Summarize conversation source data for a coding agent.' in
                                   (message.get('content') or '') for message in request['messages'])
                        owner.summary_requests += 1
                        delta, finish = {'content': 'Synthetic summary: preserve the resource fixture task and original known tool results.'}, 'stop'
                    elif request['messages'][-1]['role'] == 'tool':
                        delta, finish = {'content': 'Owned resource fixture complete.'}, 'stop'
                    else:
                        assert any(value['function']['name'] == owner.name for value in request['tools'])
                        delta = {'tool_calls': [{'index': 0, 'id': 'resource_'+str(owner.requests), 'type': 'function',
                                 'function': {'name': owner.name, 'arguments': json.dumps(owner.arguments)}}]}
                        finish = 'tool_calls'
                    frames = [{'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                              {'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]}]
                    body = b''.join(b'data: '+json.dumps(value).encode()+b'\n\n' for value in frames)+b'data: [DONE]\n\n'
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/event-stream')
                    self.send_header('Content-Length', str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    owner.times.append((time.monotonic()-start)*1000)
                except (BrokenPipeError, ConnectionResetError):
                    self.close_connection = True
                except Exception:
                    owner.errors.append(traceback.format_exc())
                    self.close_connection = True

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        assert not self.errors, self.errors


def compile_plugin(root, args, env):
    package = root/'plugin'
    (package/'sdk').mkdir(parents=True)
    shutil.copyfile(SOURCE/'agent-extensions/sdk/index.ts', package/'sdk/index.ts')
    (package/'package.json').write_text('{"type":"module"}')
    (package/'plugin.ts').write_text('''// SPDX-License-Identifier: MIT
import {definePlugin,type JsonObject} from './sdk/index.js';
let calls=0;
export default definePlugin({api:1,tools:[{name:'echo',description:'Resource qualification echo with a C SDK child',effect:'read',
 parameters:{type:'object',properties:{n:{type:'integer'}},required:['n'],additionalProperties:false},
 async execute(args,ctx){
   if(args.n===-1){while(true){}}
   return {calls:++calls,n:args.n,read:await ctx.tools.call('read_file',{path:'fixture.txt'})};
 }}],hooks:{before_request(draft){return draft;},after_request(reply){
   const message=reply.message as JsonObject;
   return padding ? {...reply,message:{...message,content:String(message.content??'')+'x'.repeat(padding)}} : reply;
 },before_tool(call){return call;},after_tool(result){return result;}},
 prompt(){return [{label:'resource-fixture',text:'Owned synthetic resource qualification only.'}];},
 context(){return [{label:'resource-fixture',text:'Preserve all tool results.'}];},session(){},cleanup(){}});
'''.replace('let calls=0;', 'let calls=0; const padding='+str(int(getattr(args,'padding_bytes',0)))+';'))
    result = subprocess.run([args.node, args.compiler, '--target', 'ES2022', '--module', 'NodeNext', '--moduleResolution', 'NodeNext',
                             '--strict', '--skipLibCheck', '--outDir', str(package), str(package/'plugin.ts')],
                            env=env, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    manifest = package/'manifest.json'
    atomic_json(manifest, {'schema': 1, 'api': 1, 'id': 'resource-fixture', 'version': '1.0.0', 'entry': './plugin.js', 'dependencies': {}})
    return manifest


class Campaign:
    def __init__(self, root, backend, route, args, env, plugin):
        self.root, self.backend, self.route, self.args = root, backend, route, args
        self.env = dict(env)
        self.project, self.state = root/'project', root/'state'
        self.project.mkdir(parents=True)
        (self.project/'fixture.txt').write_text('NATIVE-CPU-FIXTURE resource input\n')
        self.peer, self.peer_logs, self.model, self.client = None, [], None, None
        self.identity, self.identifier, self.nonce, self.control = None, None, None, None
        self.seen, self.samples, self.latencies = {}, [], []
        self.finished, self.closed = 0, False
        self.name, self.arguments = 'read_file', {'path': 'fixture.txt'}
        self.profile_args = []
        if route == 'command':
            self.name, self.arguments = 'run_command', {'argv': ['/bin/sh', '-c', 'printf x >> effects.txt'], 'timeout_ms': 1000}
        if route in ('plugin', 'codemode'):
            profile = root/'plugins.json'
            atomic_json(profile, {'schema': 1, 'node': args.node, 'runner': str(SOURCE/'agent-extensions/runner.mjs'),
                                  'plugins': [str(plugin)], 'timeout_ms': 10000})
            self.profile_args += ['--plugins', str(profile)]
            self.name, self.arguments = PLUGIN, {'n': 1}
        if route in ('mcp-stdio', 'mcp-http', 'codemode'):
            self.peer_root = root/'peer'
            self.peer_root.mkdir()
            atomic_json(self.peer_root/'upstream-config.json', {'revision': 1})
            mode = 'http-sse' if route == 'mcp-http' else 'stdio'
            argv = [args.node, str(SOURCE/'tests/agent/mcp_node_server.mjs'), args.mcp_manifest, mode, str(self.peer_root)]
            entry = {'id': 'one', 'transport': 'http' if route == 'mcp-http' else 'stdio', 'protocol': '2026-07-28',
                     'tools': [{'name': 'echo', 'effect': 'read'}]}
            if route == 'mcp-http':
                self.peer_logs = [(root/name).open('w') for name in ('peer.stdout', 'peer.stderr')]
                self.peer = subprocess.Popen(argv, env=self.env, stdout=self.peer_logs[0], stderr=self.peer_logs[1])
                endpoint = self.peer_root/'upstream-endpoint.json'
                wait(lambda: endpoint.exists() or self.peer.poll() is not None)
                assert self.peer.poll() is None, (root/'peer.stderr').read_text()
                entry['url'] = json.loads(endpoint.read_text())['url']
            else:
                entry['argv'] = argv
            profile = root/'mcp.json'
            atomic_json(profile, {'schema': 1, 'timeout_ms': 10000, 'servers': [entry]})
            self.profile_args += ['--mcp', str(profile)]
            self.name, self.arguments = MCP, {'text': 'resource fixture'}
        if route == 'codemode':
            profile = root/'codemode.json'
            atomic_json(profile, {'schema': 1, 'node': args.node, 'host': str(SOURCE/'agent-codemode/host.mjs'),
                                  'runtime_manifest': args.codemode_manifest, 'timeout_ms': 10000})
            self.profile_args += ['--codemode', str(profile)]
            code = ('const a=await tools.read_file({path:"fixture.txt"}); '
                    f'const p=await tools.{PLUGIN}({{n:1}}); const m=await tools.{MCP}({{text:"resource fixture"}}); '
                    'return {a,p,m};')
            self.name, self.arguments = 'codemode', {'code': code}
        self.binary = str(Path(args.build_dir)/'src/agent'/('test-agent-native-cli' if backend == 'native-fixture' else 'lie-agent'))
        self.call_file = root/'native-call.txt'
        self.env['LIE_AGENT_FIXTURE_MCP_CALL'] = str(self.call_file)
        self.set_call(self.name, self.arguments)
        self.model = Model(self.name, self.arguments)
        self.tag = hashlib.sha256(str(self.state.resolve()).encode()).hexdigest()[:16]
        self.tmux_socket = Path(f'/tmp/lie-agent-{os.getuid()}/{self.tag}-tmux.sock')

    def cli(self, *values, expected=(0,)):
        result = subprocess.run([self.binary, *values, '--workspace', str(self.project), '--state-dir', str(self.state)],
                                cwd=self.project, env=self.env, capture_output=True, text=True, timeout=15)
        assert result.returncode in expected, (values, result.returncode, result.stdout, result.stderr)
        assert 'AddressSanitizer' not in result.stderr and 'runtime error:' not in result.stderr, result.stderr
        return result

    def set_call(self, name, arguments):
        atomic_json(self.root/'call.json', {'name': name, 'arguments': arguments})
        self.call_file.write_text('<tool_call>'+json.dumps({'name': name, 'arguments': arguments})+'</tool_call>')
        if self.model:
            self.model.name, self.model.arguments = name, arguments

    def ipc(self, op='status'):
        value = {'schema': 1, 'op': op, 'session': self.identifier, 'nonce': self.nonce}
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(2)
            connection.connect(str(self.control))
            connection.sendall(json.dumps(value).encode()+b'\n')
            data = b''
            while b'\n' not in data:
                piece = connection.recv(4096)
                assert piece and len(data)+len(piece) <= 32768
                data += piece
        result = json.loads(data.split(b'\n')[0])
        assert result.get('nonce') == self.nonce and result.get('pid') == self.identity['pid'], result
        return result

    def database(self, query, parameters=()):
        with sqlite3.connect(self.state/'sessions'/self.identifier/'journal.sqlite', timeout=.1) as db:
            return db.execute(query, parameters).fetchall()

    def run_count(self):
        return self.database("SELECT count(*) FROM events WHERE kind='run.finished'")[0][0]

    def drain(self):
        if self.client:
            while select.select([self.client[1]], [], [], 0)[0]:
                try:
                    if not os.read(self.client[1], 65536):
                        break
                except (BlockingIOError, OSError):
                    break

    def start(self):
        common = ['--model', 'fixture', '--context', str(POLICY['context_tokens']), '--max-total-tokens',
                  str(POLICY['run_budget_tokens']), '--max-tokens', '512', '--allow-command']
        if getattr(self.args, 'auto_compact', POLICY['automatic_compaction']):
            common += ['--auto-compact']
        if self.backend == 'native-fixture':
            common += ['--backend', 'native', '--model-path', ':fixture:', '--chunk', '2']
        else:
            common += ['--endpoint', f'http://127.0.0.1:{self.model.server.server_port}/v1/chat/completions']
        start = time.monotonic()
        created = self.cli('new', '--detach', '--jsonl', *common, *self.profile_args)
        self.identifier = json.loads(created.stdout)['id']
        value = next(json.loads(line) for line in self.cli('sessions', '--jsonl').stdout.splitlines() if json.loads(line)['id']==self.identifier)
        assert value['live_verified'] and value['owner_present']
        self.identity, self.nonce = process(value['pid']), value['nonce']
        self.control = Path(f'/tmp/lie-agent-{os.getuid()}/{self.tag}-{self.identifier}.sock')
        self.start_ms = (time.monotonic()-start)*1000
        pid, fd = pty.fork()
        if not pid:
            os.chdir(self.project)
            os.execve(self.binary, [self.binary, 'attach', self.identifier, '--state-dir', str(self.state)], self.env)
        os.set_blocking(fd, False)
        self.client = pid, fd
        wait(lambda: self.cli('sessions', '--jsonl').stdout.find('"clients":1') != -1)
        self.drain()

    def turn(self):
        before = self.run_count()
        approved = False
        prompt = 'AGENT-NATIVE-MCP' if self.backend == 'native-fixture' else 'Run owned resource fixture'
        start = time.monotonic()
        os.write(self.client[1], prompt.encode()+b'\n')
        def complete():
            nonlocal approved
            self.drain()
            result = self.ipc()
            if not result['busy'] and result['state']=='waiting_approval':
                assert self.route=='command' and not approved, result
                assert self.run_count()==before+1
                approved = True
                os.write(self.client[1], b'/approve command\n')
                return False
            if not result['busy'] and self.run_count() == before+1+int(approved):
                assert result['state'] == 'idle', result
                last = json.loads(self.database("SELECT data FROM events WHERE kind='run.finished' ORDER BY seq DESC LIMIT 1")[0][0])
                assert last['exit_code'] == 0 and last['status'] == 'completed', last
                return True
            return False
        wait(complete)
        self.finished += 1
        self.latencies.append((time.monotonic()-start)*1000)

    def sample(self):
        values = descendants(self.identity['pid'])
        if self.peer:
            values += descendants(self.peer.pid)
        for item in values:
            self.seen[(item['pid'], item['start'])] = item
        owner = next(value for value in values if value['pid']==self.identity['pid'])
        result = {'turn': self.finished, 'owner': owner, 'processes': values,
                  'rss_sum_bytes': sum(value['rss_bytes'] for value in values),
                  'fds_sum': sum(value['fds'] for value in values), 'threads_sum': sum(value['threads'] for value in values)}
        assert owner['rss_bytes'] <= POLICY['owner_rss_limit_bytes'], result
        assert result['rss_sum_bytes']-owner['rss_bytes'] <= POLICY['descendant_rss_sum_limit_bytes'], result
        self.samples.append(result)

    def detach(self):
        if self.client:
            pid, fd = self.client
            os.close(fd)
            wait(lambda: os.waitpid(pid, os.WNOHANG)[0] == pid)
            self.client = None

    def cancel(self):
        """Cancel a held real tool after its observed dispatch, then stop later."""
        before = self.run_count()
        marker = self.project/'active.marker'
        if self.route in ('read', 'command'):
            self.set_call('run_command', {'argv': ['/bin/sh', '-c', 'touch active.marker; exec sleep 30'], 'timeout_ms': 30000})
        elif self.route == 'plugin':
            self.set_call(PLUGIN, {'n': -1})
        elif self.route.startswith('mcp-'):
            (self.peer_root/'upstream-hold').touch()
            prior_calls = len((self.peer_root/'upstream-calls.jsonl').read_text().splitlines())
        else:
            self.set_call('codemode', {'code': 'while(true){}'})
        monitored = None
        if self.route in ('plugin', 'codemode'):
            script = 'agent-extensions/runner.mjs' if self.route=='plugin' else 'agent-codemode/host.mjs'
            monitored = next(value for value in descendants(self.identity['pid'])
                             if script.encode() in (Path('/proc')/str(value['pid'])/'cmdline').read_bytes() and
                             (Path('/proc')/str(value['pid'])/'exe').resolve() == Path(self.args.node))
        prompt = 'AGENT-NATIVE-MCP' if self.backend == 'native-fixture' else 'Run owned held resource fixture'
        os.write(self.client[1], prompt.encode()+b'\n')
        if self.route in ('read', 'command'):
            wait(lambda: self.ipc()['state']=='waiting_approval')
            before = self.run_count()
            os.write(self.client[1], b'/approve command\n')
            wait(marker.exists)
        elif monitored:
            wait(lambda: self.ipc()['busy'] and (value := process(monitored['pid'])) and
                 value['cpu_seconds']-monitored['cpu_seconds'] >= .1)
        elif self.route.startswith('mcp-'):
            wait(lambda: len((self.peer_root/'upstream-calls.jsonl').read_text().splitlines()) == prior_calls+1)
        self.sample()
        start = time.monotonic()
        acknowledgement = self.ipc('cancel')
        ack_ms = (time.monotonic()-start)*1000
        def settled():
            self.drain()
            value = self.ipc()
            return not value['busy'] and self.run_count()==before+1 and value
        final = wait(settled, POLICY['cancel_timeout_ms']/1000)
        elapsed = (time.monotonic()-start)*1000
        assert elapsed <= POLICY['cancel_timeout_ms'] and final['pid']==self.identity['pid']
        self.sample()
        return {'phase': self.route, 'ack_ms': ack_ms, 'quiescent_ms': elapsed,
                'state': final['state'], 'needs_reconciliation': final['needs_reconciliation']}

    def stop(self):
        for value in descendants(self.identity['pid']):
            self.seen[(value['pid'], value['start'])] = value
        self.detach()
        start = time.monotonic()
        ack = self.ipc('stop')
        ack_ms = (time.monotonic()-start)*1000
        wait(lambda: gone(self.identity), POLICY['stop_timeout_ms']/1000)
        elapsed = (time.monotonic()-start)*1000
        assert elapsed <= POLICY['stop_timeout_ms']
        # The HTTP SDK belongs to this driver, not to the C owner. Its lifetime
        # is checked separately; every C-owned descendant must already be gone.
        owned = [value for value in self.seen.values() if not self.peer or value['pid']!=self.peer.pid]
        assert all(gone(value) for value in owned), [value for value in owned if not gone(value)]
        pane_status = subprocess.run([self.args.tmux, '-S', str(self.tmux_socket), 'display-message', '-p',
                                      '-t', 'lie_'+self.identifier, '#{pane_dead_status}'],
                                     env=self.env,capture_output=True,text=True,timeout=5)
        assert pane_status.returncode==0 and pane_status.stdout.strip()=='0', (pane_status.returncode,pane_status.stdout,pane_status.stderr)
        storage = json.loads(self.cli('storage','--jsonl').stdout)
        assert storage['charged_bytes']<=storage['limit_bytes']
        native_retirement = None
        if self.backend=='native-fixture':
            native_retirement = json.loads(self.database("SELECT data FROM events WHERE kind='native.retirement' ORDER BY seq DESC LIMIT 1")[0][0])
            assert native_retirement['model_retired'] and not native_retirement['lease_held'] and native_retirement['retained_sequences']==0
            lock = Path(f'/tmp/lie-agent-{os.getuid()}/{self.tag}-native-fixture.lock')
            with lock.open('rb') as lease:
                fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.closed = True
        return {'ack_ms': ack_ms, 'owner_exited_ms': elapsed, 'owned_process_identities_retired': len(owned),
                'actual_owner_exit_code':0,'native_retirement':native_retirement,'final_storage':storage}

    def validate(self, count):
        assert self.finished == count
        effects = [(state, json.loads(intent), json.loads(result) if result else None)
                   for state,intent,result in self.database('SELECT state,arguments,result FROM effects ORDER BY rowid')]
        assert effects and all(state=='completed' for state,_,_ in effects), effects[-4:]
        roots = [item for state,intent,item in effects if intent['name']==self.name]
        assert len(roots)==count, (len(roots), count)
        if self.route=='command':
            assert (self.project/'effects.txt').read_text() == 'x'*count
        if self.route=='codemode':
            for index,result in enumerate(roots,1):
                value=result['value']
                assert value['worker_retired'] and value['sdk_calls_retired']
                assert value['workers_started']==value['workers_exited']==index, value
        if self.route in ('mcp-stdio','mcp-http','codemode'):
            calls=[json.loads(line) for line in (self.peer_root/'upstream-calls.jsonl').read_text().splitlines()]
            assert len(calls)==count and all(value['counter']==index for index,value in enumerate(calls,1))
        admitted=sum(json.loads(value)['model_requests'] for value, in self.database("SELECT data FROM events WHERE kind='run.finished'"))
        summaries=sum(json.loads(value).get('purpose')=='compaction' and json.loads(value).get('admitted')
                      for value, in self.database("SELECT data FROM events WHERE kind='context.budget'"))
        assert admitted==2*count+summaries,(admitted,count,summaries)
        if self.backend=='http':
            assert self.model.requests==admitted and self.model.summary_requests==summaries
        else:
            status=self.ipc()['native']
            assert status['synthetic'] and not status['retirement_blocked'] and status['retained_sequences']==0
            assert status['operations']==admitted, status
        steady=[value for value in self.samples if value['turn']>=self.args.warmup]
        baseline=steady[0]
        assert max(len(value['processes']) for value in steady) <= len(baseline['processes'])+POLICY['idle_process_growth_limit'], steady
        assert max(value['fds_sum'] for value in steady) <= baseline['fds_sum']+POLICY['idle_fd_growth_limit'], steady
        return {'effects_completed':len(effects), 'root_tools':count,
                'journal_bytes':(self.state/'sessions'/self.identifier/'journal.sqlite').stat().st_size,
                'http_model_requests': self.model.requests,'compaction_model_requests':summaries,
                'compactions':self.database("SELECT count(*) FROM events WHERE kind='context.compacted'")[0][0],
                'native_operations':admitted if self.backend=='native-fixture' else 0}

    def cleanup(self):
        self.detach()
        if self.identifier and not self.closed:
            self.cli('stop', self.identifier, expected=(0, 1, 4))
        if self.peer:
            if self.peer.poll() is None:
                self.peer.terminate()
            status=self.peer.wait(timeout=5)
            assert status in (0, -signal.SIGTERM), status
            for output in self.peer_logs:
                output.close()
        if self.model:
            self.model.close()
        if getattr(self,'tmux_socket',None) and self.tmux_socket.exists():
            subprocess.run([self.args.tmux,'-S',str(self.tmux_socket),'kill-server'],env=self.env,capture_output=True,timeout=5)


def summary(values):
    ordered=sorted(values)
    return {'count':len(values),'min':min(values),'median':statistics.median(values),
            'p95':ordered[min(len(ordered)-1, int(.95*len(ordered)))],'max':max(values)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ('build-dir','node','compiler','tmux','codemode-manifest','mcp-manifest','output'):
        parser.add_argument('--'+option,required=True)
    parser.add_argument('--cycles',type=int,default=POLICY['cycles'])
    parser.add_argument('--warmup',type=int,default=POLICY['warmup'])
    parser.add_argument('--backends',nargs='+',choices=POLICY['backends'],default=POLICY['backends'])
    parser.add_argument('--routes',nargs='+',choices=POLICY['routes'],default=POLICY['routes'])
    args=parser.parse_args()
    assert args.cycles>=1 and args.warmup>=1
    for name in ('build_dir','node','compiler','tmux','codemode_manifest','mcp_manifest','output'):
        setattr(args,name,str(Path(getattr(args,name)).resolve()))
    env=dict(os.environ,TERM='xterm-256color',GIT_CONFIG_GLOBAL='/dev/null',GIT_CONFIG_NOSYSTEM='1',LIE_AGENT_TMUX=args.tmux)
    for key in ('TMUX','TMUX_PANE','NODE_OPTIONS','NODE_PATH','NODE_COMPILE_CACHE','LIE_AGENT_BACKEND','LIE_AGENT_MODEL_PATH',
                'LIE_AGENT_FIXTURE_PREFILL_GATE','LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE'):
        env.pop(key,None)
    scratch=Path(tempfile.mkdtemp(prefix='lie-agent-resources-'))
    report={'schema':1,'scope':POLICY['scope'],'policy':POLICY,'policy_sha256':sha(POLICY_PATH),
            'cycles':args.cycles,'warmup':args.warmup,'cases':[],'passed':False,'scratch':str(scratch),
            'binary_sha256':{name:sha(Path(args.build_dir)/'src/agent'/name) for name in ('lie-agent','lie-agent-child','test-agent-native-cli')},
            'rss_sum_counts_shared_pages_per_process':True,'idle_samples_not_continuous_peak_measurement':True,
            'useful_task_or_model_token_cost_qualified':False,'real_inference':False,'dependency_installation':False}
    report['platform']={'system':platform.system(),'release':platform.release(),'machine':platform.machine(),
                        'clock_ticks':os.sysconf('SC_CLK_TCK'),'cpu_affinity':sorted(os.sched_getaffinity(0)),
                        'dedicated_host_or_controlled_system_load':False}
    report['source_sha256']={str(path.relative_to(SOURCE)):sha(path) for path in
                            [SOURCE/'tools/agent-resource-qualification.py',SOURCE/'tests/agent/native_fixture.c',
                             SOURCE/'tests/fake_executor.c',SOURCE/'agent-codemode/host.mjs',
                             SOURCE/'agent-extensions/runner.mjs',SOURCE/'tests/agent/mcp_node_server.mjs',
                             *sorted((SOURCE/'src/agent').glob('*.c')),*sorted((SOURCE/'src/agent').glob('*.h'))]}
    atomic_json(args.output,report)
    try:
        plugin=compile_plugin(scratch,args,env)
        for backend in args.backends:
            for route in args.routes:
                case=Campaign(scratch/(backend+'-'+route),backend,route,args,env,plugin)
                try:
                    case.start()
                    for index in range(args.cycles+args.warmup):
                        case.turn()
                        if index+1==args.warmup or (index+1-args.warmup)%POLICY['sample_every']==0 or index+1==args.cycles+args.warmup:
                            case.sample()
                    validation=case.validate(args.cycles+args.warmup)
                    completed={'backend':backend,'route':route,'validation':validation,'samples':case.samples,
                               'cold_turn_ms':case.latencies[0],'startup_ms':case.start_ms,
                               'steady_turn_ms':summary(case.latencies[args.warmup:]),
                               'synthetic_model_handler_ms':summary(case.model.times) if case.model.times else None}
                    completed['cancel']=case.cancel()
                    completed['stop']=case.stop()
                    report['cases'].append(completed)
                    atomic_json(args.output,report)
                    print(json.dumps({'backend':backend,'route':route,'steady_turn_ms':completed['steady_turn_ms'],
                                      'cancel':completed['cancel'],'stop_owner_exited_ms':completed['stop']['owner_exited_ms']}),flush=True)
                finally:
                    case.cleanup()
        report['passed']=True
    except BaseException:
        report['failure']=traceback.format_exc()
        atomic_json(args.output,report)
        raise
    else:
        atomic_json(args.output,report)
        shutil.rmtree(scratch)
    print('CPU resource qualification passed; no real model or useful-task cost claim.',flush=True)


if __name__=='__main__':
    main()
