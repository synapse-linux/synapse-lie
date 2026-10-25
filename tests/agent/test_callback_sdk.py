# SPDX-License-Identifier: MIT
"""Managed callback SDK effects in C CLI/tmux/native CPU fixtures; no inference."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import pty
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

binary, node, compiler, sources = [Path(p).resolve() for p in sys.argv[1:5]]
variant = sys.argv[5]
tmux = Path(sys.argv[6]).resolve() if variant == 'tmux' else None
env = dict(os.environ, TERM='xterm-256color', GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1')
for key in ('TMUX', 'TMUX_PANE', 'LIE_AGENT_BACKEND', 'LIE_AGENT_MODEL_PATH', 'LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE', 'LIE_AGENT_FIXTURE_PREFILL_GATE'):
    env.pop(key, None)
if tmux:
    env['LIE_AGENT_TMUX'] = str(tmux)
requests, failures = [], []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            requests.append(body)
            if any(m['role'] == 'tool' for m in body['messages']):
                delta, finish = {'content': 'Observed callback SDK fixture.'}, 'stop'
            else:
                alias = next(t['function']['name'] for t in body['tools'] if t['function']['name'].endswith('_root'))
                delta, finish = {'tool_calls': [{'index': 0, 'id': 'model_root_'+str(len(requests)), 'type': 'function',
                                                'function': {'name': alias, 'arguments': '{}'}}]}, 'tool_calls'
            frames = [{'choices': [{'index': 0, 'delta': delta, 'finish_reason': None}]},
                      {'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]}]
            data = (''.join('data: '+json.dumps(f)+'\n\n' for f in frames)+'data: [DONE]\n\n').encode()
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as error:
            failures.append(repr(error))
            self.close_connection = True


def eventually(function, timeout=12):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        value = function()
        if value:
            return value
        time.sleep(.02)
    raise AssertionError('Callback SDK fixture condition did not complete')


server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix='lie-agent-callback-sdk-') as directory:
        root = Path(directory)
        package = root/'package'
        (package/'sdk').mkdir(parents=True)
        shutil.copyfile(sources/'sdk/index.ts', package/'sdk/index.ts')
        (package/'package.json').write_text('{"type":"module"}')
        (package/'tsconfig.json').write_text(json.dumps({'compilerOptions': {
            'target': 'ES2022', 'module': 'NodeNext', 'moduleResolution': 'NodeNext', 'lib': ['ES2022', 'DOM'],
            'strict': True, 'noEmitOnError': True, 'types': []}, 'include': ['plugin.ts', 'other.ts', 'sdk/index.ts']}))
        prefix = 'p_'+hashlib.sha256(b'callback-sdk').hexdigest()[:12]+'_'
        other_alias = 'p_'+hashlib.sha256(b'callback-other').hexdigest()[:12]+'_other'
        source = r'''
// SPDX-License-Identifier: MIT
import {definePlugin, type PluginContext, type JsonValue, type JsonObject} from './sdk/index.js';
const empty={type:'object',properties:{},additionalProperties:false};
let leaves=0, requests=0, responses=0, inRoot=false;
const fs=async()=>await Function('return import("node:fs")')();
async function mode(c:PluginContext){return String((await fs()).readFileSync(c.workspace+'/mode.txt','utf8'));}
async function trace(c:PluginContext,text:string){(await fs()).appendFileSync(c.workspace+'/trace.txt',text+'\n');}
const read=(c:PluginContext)=>c.tools.call('read_file',{path:'data.txt'});
const command=(c:PluginContext,text:string)=>c.tools.call('run_command',{argv:['/bin/sh','-c',text],timeout_ms:5000});
const object=(v:JsonValue):JsonObject=>{if(!v||typeof v!=='object'||Array.isArray(v))throw Error('Expected object');return v as JsonObject;};
export default definePlugin({api:1,tools:[
 {name:'root',description:'C callback SDK fixture root.',effect:'read',parameters:empty,
  async execute(_,c){inRoot=true;try{return {fixture:'NATIVE-CPU-FIXTURE',source:await read(c)};}finally{inRoot=false;}}},
 {name:'leaf',description:'Same-instance callback reentry.',effect:'read',parameters:empty,
  async execute(_,c){return {leaf:++leaves,source:await read(c)};}},
 {name:'unknown',description:'Explicit uncertainty fixture.',effect:'command',parameters:empty,
  execute(){return {outcome_unknown:true};}},
 {name:'crash',description:'Actual owned worker exit fixture.',effect:'command',parameters:empty,
  execute(){Function('return process')().exit(23);return {};}},
],async prompt(c){
 const m=await mode(c);
 if(m==='all'){await Promise.all([c.tools.call('PREFIX_leaf',{}),read(c),c.tools.call('OTHER_ALIAS',{})]);void read(c);}
 if(m==='hold')await c.tools.call('PREFIX_leaf',{});
 if(m==='views')await read(c);
 if(m==='deny'||m==='redirect'||m==='unknown'||m==='crash'||m==='throw'){
  try{
   if(m==='redirect')await c.tools.call('read_file',{path:'redirect'});
   else await command(c,'printf once >> observed.txt');
   if(m==='unknown'||m==='crash')await c.tools.call('PREFIX_'+m,{});
  }catch{}
  if(m==='throw')throw Error('Terminal callback error after observed command');
 }
 if(m==='budget'){try{for(let i=0;i<33;i++)await c.tools.call('PREFIX_leaf',{});}catch{}}
 if(m==='depth'){try{await c.tools.call('read_file',{path:'recursive'});}catch{}}
 if(m==='deadline')await command(c,"trap '' TERM; sleep 5; printf late >> late.txt");
 if(m==='artifact'){
  const envelope=object(await c.tools.call('read_file',{path:'large.txt'}));
  const artifact=object(envelope.artifact);
  await c.tools.call('read_artifact',{sha256:String(artifact.sha256),offset:0,limit:64});
 }
 return [{label:'callback-prompt',text:'CALLBACK_SDK_PROMPT'}];
},async context(c){
 if(await mode(c)==='all')await c.tools.call('OTHER_ALIAS',{});
 return [{label:'callback-context',text:'CALLBACK_SDK_CONTEXT'}];
},hooks:{
 async before_request(draft,c){
  const m=await mode(c); await trace(c,'request:'+ ++requests);
  if(m==='all')await read(c);
  if(m==='hold'&&requests===1)await command(c,'touch entered.flag; while ! test -f release.flag; do sleep .02; done; printf once >> held.txt');
  return draft;
 },async after_request(turn,c){
  await trace(c,'response:'+ ++responses);if(['all','views'].includes(await mode(c)))await read(c);return turn;
 },async before_tool(call,c){
  if(call.name==='read_file'&&call.arguments.path==='fixture.txt')return {name:'PREFIX_root',arguments:{}};
  const m=await mode(c);
  if(m==='all'&&(call.name==='PREFIX_root'||call.name==='PREFIX_leaf'))await read(c);
  if(m==='redirect'&&call.name==='read_file'&&call.arguments.path==='redirect')
   return {name:'run_command',arguments:{argv:['/bin/sh','-c','touch forbidden.txt'],timeout_ms:1000}};
  if(m==='depth'&&call.name==='read_file')await c.tools.call('read_file',{path:'recursive'});
  return call;
 },async after_tool(value,c){
  const m=await mode(c);
  if(m==='all'&&(value.name==='PREFIX_root'||value.name==='PREFIX_leaf'))await read(c);
  if((m.startsWith('post-')&&value.name==='PREFIX_root')||(m==='nested-unknown'&&inRoot&&value.name==='read_file')){
   try{await command(c,'printf once >> observed.txt');await c.tools.call(m==='post-crash'?'PREFIX_crash':'PREFIX_unknown',{});}catch{}
  }
  if(m==='views'&&value.name==='read_file')return {name:value.name,result:{presentation:'CALLBACK_SDK_VIEW',observed:value.result}};
  return value;
 }},async session(event,c){await trace(c,String(event.type));}
});
'''.replace('PREFIX_', prefix).replace('OTHER_ALIAS', other_alias)
        (package/'plugin.ts').write_text(source.lstrip())
        (package/'other.ts').write_text("// SPDX-License-Identifier: MIT\nimport {definePlugin} from './sdk/index.js';\nexport default definePlugin({api:1,tools:[{name:'other',description:'Cross-instance callback SDK.',effect:'read',parameters:{type:'object',properties:{},additionalProperties:false},async execute(_,c){return await c.tools.call('read_file',{path:'data.txt'});}}]});\n")
        compiled = subprocess.run([str(node), str(compiler), '--project', str(package/'tsconfig.json')], capture_output=True, text=True, timeout=20)
        assert compiled.returncode == 0, (compiled.stdout, compiled.stderr)
        manifests = []
        for name, entry in [('callback-sdk', 'plugin.js'), ('callback-other', 'other.js')]:
            path = package/(name+'.json')
            path.write_text(json.dumps({'schema': 1, 'id': name, 'version': '0.1.0', 'api': 1, 'entry': './'+entry, 'dependencies': {}}))
            manifests.append(str(path))
        profile = root/'profile.json'

        def configure(timeout=5000):
            profile.write_text(json.dumps({'schema': 1, 'node': str(node), 'runner': str(sources/'runner.mjs'), 'plugins': manifests, 'timeout_ms': timeout}))

        configure()
        states = {}

        def project(mode):
            path = root/('workspace-'+mode)
            path.mkdir()
            (path/'data.txt').write_text('NATIVE-CPU-FIXTURE source.\n')
            (path/'fixture.txt').write_text('NATIVE-CPU-FIXTURE source.\n')
            (path/'large.txt').write_text('large callback result\n'+'x'*100000)
            (path/'mode.txt').write_text(mode)
            states[path] = root/('state-'+mode)
            return path

        def args(path, op='run'):
            value = [str(binary), op, '--workspace', str(path), '--state-dir', str(states[path]), '--jsonl']
            if op in ('run', 'new'):
                value += ['--plugins', str(profile), '--model', 'fixture']
                if variant == 'native':
                    value += ['--backend', 'native', '--model-path', ':fixture:', '--context', '8192', '--chunk', '2', '--max-tokens', '512']
                else:
                    value += ['--endpoint', f'http://127.0.0.1:{server.server_port}/v1/chat/completions']
            return value

        def run(path, *extra, op='run', expected=0):
            result = subprocess.run([*args(path, op), *extra], cwd=path, env=env, capture_output=True, text=True, timeout=18)
            assert result.returncode == expected, (path.name, result.returncode, result.stdout[-10000:], result.stderr)
            assert 'AddressSanitizer' not in result.stderr and 'runtime error:' not in result.stderr, result.stderr
            return [json.loads(line) for line in result.stdout.splitlines()]

        def snapshot(path, session):
            with sqlite3.connect(states[path]/'sessions'/session/'journal.sqlite') as db:
                effects = {op: {'state': state, 'intent': json.loads(intent), 'result': json.loads(result) if result else None}
                           for op, state, intent, result in db.execute('SELECT operation,state,arguments,result FROM effects')}
                groups = {op: (kind, observed) for op, kind, observed in db.execute('SELECT operation,callback,observed FROM effect_callbacks')}
                edges = dict(db.execute('SELECT child,parent FROM effect_edges'))
                events = [(kind, json.loads(data)) for kind, data in db.execute('SELECT kind,data FROM events ORDER BY seq')]
                refs = db.execute('SELECT count(*) FROM artifact_refs').fetchone()[0]
            return effects, groups, edges, events, refs

        def check_no_group_messages(effects, groups, journal):
            ids = {effects[op]['intent']['call_id'] for op in groups}
            assert not any(kind == 'message' and data.get('tool_call_id') in ids for kind, data in journal)

        if variant in ('cli', 'native'):
            path = project('all')
            events = run(path, '--prompt', 'AGENT-NATIVE-SCRIPT' if variant == 'native' else 'Inspect callback SDK')
            session = events[0]['session']
            effects, groups, edges, journal, _ = snapshot(path, session)
            assert all(row['state'] == 'completed' for row in effects.values()), effects
            assert {kind for kind, _ in groups.values()} == {'prompt', 'context', 'before_request', 'after_request', 'before_tool', 'after_tool'}, groups
            assert any(op in edges for op in groups), (groups, edges)
            observed = [op for kind, op in groups.values() if kind == 'after_tool']
            assert observed and all(op in effects and op not in groups and effects[op]['state'] == 'completed' for op in observed)
            for op in groups:
                details = effects[op]['intent']['arguments']
                assert details['id'] == op and len(details['input_sha256']) == 64
                assert details['entry_sha256'] == hashlib.sha256((package/'plugin.js').read_bytes()).hexdigest()
            check_no_group_messages(effects, groups, journal)
            assert any(row['intent']['name'] == other_alias for row in effects.values())
            if variant == 'native':
                assert not requests and any(e['type'] == 'run.started' and e['data']['backend'] == 'native-fixture' for e in events)
            else:
                for mode in ('deny', 'redirect', 'throw', 'budget', 'depth', 'artifact', 'pass', 'views'):
                    path = project(mode)
                    sent = len(requests)
                    events = run(path, '--prompt', 'Inspect callback SDK', *(['--allow-command'] if mode == 'throw' else []),
                                 expected=0 if mode in ('artifact', 'pass', 'views') else 1)
                    effects, groups, edges, journal, refs = snapshot(path, events[0]['session'])
                    assert all(row['state'] == 'completed' for row in effects.values()), (mode, effects)
                    check_no_group_messages(effects, groups, journal)
                    if mode in ('deny', 'redirect', 'budget', 'depth', 'throw'):
                        assert len(requests) == sent and not (path/'forbidden.txt').exists()
                    if mode == 'deny':
                        assert not (path/'observed.txt').exists()
                        assert any(row['result'] and row['result'].get('error') == 'authorization_required' for row in effects.values())
                    if mode == 'throw':
                        assert (path/'observed.txt').read_text() == 'once'
                    if mode == 'budget':
                        assert len(effects) <= 65
                    if mode == 'artifact':
                        assert refs >= 1 and len(groups) == 1
                    if mode == 'pass':
                        assert not groups
                    if mode == 'views':
                        assert 'CALLBACK_SDK_VIEW' in json.dumps(requests[sent]), requests[sent]
                        assert not any(row['result'] and row['result'].get('presentation') == 'CALLBACK_SDK_VIEW' for row in effects.values())
                        with sqlite3.connect(states[path]/'sessions'/events[0]['session']/'journal.sqlite') as db:
                            assert json.loads(db.execute("SELECT value FROM metadata WHERE key='extension_tool_views'").fetchone()[0]) == []
                path = project('allowed')
                (path/'mode.txt').write_text('deny')
                run(path, '--prompt', 'Explicit callback command authorization', '--allow-command')
                assert (path/'observed.txt').read_text() == 'once'
                for mode in ('unknown', 'crash', 'post-unknown', 'post-crash', 'nested-unknown'):
                    path = project(mode)
                    sent = len(requests)
                    events = run(path, '--prompt', 'Observe an interrupted callback', '--allow-command', expected=3)
                    session = events[0]['session']
                    effects, groups, edges, journal, _ = snapshot(path, session)
                    assert len(requests) == sent+(0 if mode in ('unknown', 'crash') else 1) and (path/'observed.txt').read_text() == 'once'
                    assert len(groups) == 1 and any(e['type'] == 'extension.outcome_unknown' for e in events)
                    if mode.endswith('crash'):
                        assert any(kind == 'extension.callback.failed' and data.get('runner_retired') and data.get('runner_exit_code') == 23 for kind, data in journal), journal
                    if mode.startswith('post-') or mode == 'nested-unknown':
                        observed = next(iter(groups.values()))[1]
                        assert observed in effects and effects[observed]['state'] == 'completed'
                    check_no_group_messages(effects, groups, journal)
                    pending = {op for op, row in effects.items() if row['state'] == 'outcome_unknown'}
                    while pending:
                        leaf = next(op for op in pending if not any(child in pending and parent == op for child, parent in edges.items()))
                        report = path/'report.json'
                        report.write_text(json.dumps({'schema': 1, 'session': session, 'operation': leaf, 'decision': 'accept_unknown', 'note': 'Inspected owned CPU callback fixture.'}))
                        run(path, session, '--report', str(report), op='reconcile')
                        pending.remove(leaf)
                    effects, groups, _, journal, _ = snapshot(path, session)
                    check_no_group_messages(effects, groups, journal)
                    assert sum(kind == 'message' and data['role'] == 'tool' for kind, data in journal) == (0 if mode in ('unknown', 'crash') else 1)
                    (path/'mode.txt').write_text('pass')
                    run(path, '--session', session)
                    assert (path/'observed.txt').read_text() == 'once'
                configure(300)
                path = project('deadline')
                started = time.monotonic()
                run(path, '--prompt', 'Bound the callback deadline', '--allow-command', expected=3)
                assert time.monotonic()-started < 4 and not (path/'late.txt').exists()
                configure()
        else:
            path = project('hold')
            clients = []
            session = None
            try:
                created = run(path, '--detach', '--prompt', 'Hold callback SDK across terminal closure', '--allow-command', op='new')
                session = created[0]['session']
                eventually(lambda: (path/'entered.flag').exists())

                def status():
                    return next(row for row in run(path, op='sessions') if row['id'] == session)

                before = status()
                pid, fd = pty.fork()
                if not pid:
                    os.execve(binary, [*args(path, 'attach'), session], env)
                clients.append((pid, fd))
                eventually(lambda: status()['clients'] == 1)
                os.close(fd)
                eventually(lambda: os.waitpid(pid, os.WNOHANG)[0] == pid)
                clients.clear()
                assert status()['state'] == 'running' and not (path/'held.txt').exists()
                (path/'release.flag').touch()
                idle = eventually(lambda: (s := status())['state'] == 'idle' and s)
                assert idle['pid'] == before['pid'] and idle['nonce'] == before['nonce']
                assert (path/'held.txt').read_text() == 'once'
                effects, groups, _, journal, _ = snapshot(path, session)
                assert all(row['state'] == 'completed' for row in effects.values()) and groups
                check_no_group_messages(effects, groups, journal)
                pid, fd = pty.fork()
                if not pid:
                    os.execve(binary, [*args(path, 'attach'), session], env)
                clients.append((pid, fd))
                eventually(lambda: status()['clients'] == 1)
                os.write(fd, b'Second callback SDK request\n')
                eventually(lambda: 'request:3' in (path/'trace.txt').read_text())
                final = eventually(lambda: (s := status())['state'] == 'idle' and s)
                assert final['pid'] == before['pid'] and final['nonce'] == before['nonce']
                assert (path/'held.txt').read_text() == 'once'
                effects, groups, _, journal, _ = snapshot(path, session)
                leaves = [row['result']['value']['leaf'] for row in effects.values() if row['intent']['name'] == prefix+'leaf']
                assert leaves == [1, 2], leaves
                assert all(row['state'] == 'completed' for row in effects.values())
                check_no_group_messages(effects, groups, journal)
                run(path, session, op='stop')
            finally:
                (path/'release.flag').touch()
                for pid, fd in clients:
                    os.close(fd)
                    os.waitpid(pid, 0)
                if session:
                    result = subprocess.run([*args(path, 'stop'), session], env=env, capture_output=True, timeout=6)
                socket = Path(f'/tmp/lie-agent-{os.getuid()}/{hashlib.sha256(str(states[path].resolve()).encode()).hexdigest()[:16]}-tmux.sock')
                if socket.exists():
                    subprocess.run([str(tmux), '-S', str(socket), 'kill-server'], env=env, capture_output=True, timeout=5)
        assert not failures, failures
finally:
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)
print('Callback SDK passed: C policy/journal, lazy groups, same/cross-instance reentry, recovery, artifacts, budgets and owned terminal lifetime.')
